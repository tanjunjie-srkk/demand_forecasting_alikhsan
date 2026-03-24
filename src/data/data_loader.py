from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def read_skuerp_csv(path: str | Path) -> pd.DataFrame:
    """Read SKU ERP file while repairing malformed rows."""
    expected_cols = 13

    def fix_bad_line(fields: list[str]) -> list[str]:
        if len(fields) > expected_cols:
            return fields[: expected_cols - 1] + [",".join(fields[expected_cols - 1 :])]
        if len(fields) < expected_cols:
            return fields + [""] * (expected_cols - len(fields))
        return fields

    last_error: Exception | None = None
    for enc in ["utf-8", "utf-8-sig", "utf-16", "latin1", "cp1252"]:
        try:
            return pd.read_csv(
                path,
                encoding=enc,
                engine="python",
                on_bad_lines=fix_bad_line,
            )
        except UnicodeDecodeError as err:
            last_error = err

    if last_error is not None:
        raise last_error

    raise RuntimeError("Unable to read SKU ERP CSV with supported encodings.")


def load_datasets(data_config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    sales = pd.read_csv(data_config["sales_path"])
    skuerp = read_skuerp_csv(data_config["skuerp_path"])
    outlet_master = pd.read_csv(data_config["outlet_master_path"])

    datasets = {
        "sales": sales,
        "skuerp": skuerp,
        "outlet_master": outlet_master,
    }

    if "stock_lock_path" in data_config:
        datasets["stock_lock"] = pd.read_csv(data_config["stock_lock_path"])

    return datasets


def _join_stock_lock(
    df: pd.DataFrame,
    stock_lock: pd.DataFrame,
) -> pd.DataFrame:
    """Join stock lock data and derive outlet capacity features."""
    sl = stock_lock.rename(columns={"Outlet Code": "Outlet"}).copy()
    df = df.merge(sl, on="Outlet", how="left")

    # stock_lock_total: overall outlet capacity (store size proxy)
    df.rename(columns={"Grand Total": "stock_lock_total"}, inplace=True)

    # stock_lock_division: capacity for the SKU's own division (FTW/APP/EQT)
    division_cols = {"FTW", "APP", "EQT"}
    df["stock_lock_division"] = df.apply(
        lambda r: r.get(r["Division"]) if r["Division"] in division_cols else None,
        axis=1,
    )
    df["stock_lock_division"] = pd.to_numeric(df["stock_lock_division"], errors="coerce")

    # stock_lock_division_share: how much of the outlet is allocated to this division
    df["stock_lock_division_share"] = (
        df["stock_lock_division"] / df["stock_lock_total"]
    ).fillna(0)

    # Drop raw FTW/APP/EQT columns (already captured in derived features)
    df.drop(columns=["FTW", "APP", "EQT"], inplace=True, errors="ignore")

    return df


def build_weekly_timeseries(
    sales: pd.DataFrame,
    skuerp: pd.DataFrame,
    outlet_master: pd.DataFrame,
    stock_lock: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sales_base = sales.copy()
    sales_base["Sales Date"] = pd.to_datetime(sales_base["Sales Date"], errors="coerce")
    sales_base = sales_base.dropna(subset=["Sales Date"])

    sales_base["Week Start"] = sales_base["Sales Date"].dt.to_period("W-MON").dt.start_time

    sales_enriched = (
        sales_base.merge(skuerp, on="Skuerp", how="left").merge(outlet_master, on="Outlet", how="left")
    )

    weekly_sku_ts = (
        sales_enriched.groupby(
            [
                "Week Start",
                "Skuerp",
                "SKU",
                "Size",
                "Descr",
                "Division",
                "Brand",
                "Category",
                "Subcate",
                "Gender",
                "Color",
                "Product Life Cycle",
                "Inventory Type",
            ],
            as_index=False,
        )[["Sales Qty", "Sales Amount"]]
        .sum()
        .sort_values(["Skuerp", "Week Start"])
    )

    weekly_sku_outlet_ts = (
        sales_enriched.groupby(
            [
                "Week Start",
                "Skuerp",
                "Outlet",
                "Outlet Name",
                "Kluster",
                "Region",
                "State",
                "Shop Category",
                "Property Type",
                "Status",
                "Store Banner",
                "Area SQFT",
                "SKU",
                "Size",
                "Descr",
                "Division",
                "Brand",
                "Category",
                "Subcate",
                "Gender",
                "Color",
                "Product Life Cycle",
                "Inventory Type",
            ],
            as_index=False,
        )[["Sales Qty", "Sales Amount"]]
        .sum()
        .sort_values(["Skuerp", "Outlet", "Week Start"])
    )

    if stock_lock is not None:
        weekly_sku_outlet_ts = _join_stock_lock(weekly_sku_outlet_ts, stock_lock)

    return weekly_sku_ts, weekly_sku_outlet_ts
