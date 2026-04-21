"""
incoming_stock.py
-----------------
Forward-looking incoming stock calculation.

Definition
~~~~~~~~~~
Incoming stock as of a *reference_date* = all PO lines where:
    1. PO Create Date  < reference_date          (order was already placed)
    2. Rcv Date       >= reference_date           (goods not yet received)
    3. Rcv Date        < reference_date + lead_time_window_days
                                                  (will arrive within planning horizon)

This is intentionally different from the backward-looking approach of
grouping by the month in which goods were received.
"""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _prepare_rcv(
    df_rcv: pd.DataFrame,
    df_sku_master: pd.DataFrame,
    aggregation_keys: list[str],
) -> pd.DataFrame:
    """
    Coerce date columns, join SKU master, and return a clean receiving DataFrame.

    Missing SKU mappings are logged as a warning and excluded.
    """
    df = df_rcv.copy()

    # --- coerce dates & quantities ----------------------------------------
    df["PO Create Date"] = pd.to_datetime(df["PO Create Date"], errors="coerce")
    df["Rcv Date"] = pd.to_datetime(df["Rcv Date"], errors="coerce")
    df["Rcv Qty"] = pd.to_numeric(df["Rcv Qty"], errors="coerce").fillna(0)

    bad_dates = df["PO Create Date"].isna().sum() + df["Rcv Date"].isna().sum()
    if bad_dates:
        warnings.warn(
            f"[incoming_stock] {bad_dates} rows have unparseable dates and will be excluded.",
            stacklevel=3,
        )
    df = df.dropna(subset=["PO Create Date", "Rcv Date"])

    # --- join SKU master for aggregation keys -----------------------------
    # Deduplicate SKU master to avoid row explosion on merge
    sku_cols = ["Skuerp"] + [k for k in aggregation_keys if k != "Skuerp"]
    sku_lookup = (
        df_sku_master[sku_cols]
        .drop_duplicates(subset=["Skuerp"])
        .copy()
    )

    merged = df.merge(sku_lookup, on="Skuerp", how="left")

    null_mask = merged[aggregation_keys].isnull().any(axis=1)
    n_missing = null_mask.sum()
    if n_missing:
        warnings.warn(
            f"[incoming_stock] {n_missing} rows ({n_missing / len(merged):.1%}) "
            f"have no match in SKU master for keys {aggregation_keys}. They will be excluded.",
            stacklevel=3,
        )
    merged = merged[~null_mask].copy()

    print(
        f"  [prepare] {len(merged):,} rows after date coercion + SKU join "
        f"({n_missing:,} excluded for missing SKU mapping)"
    )
    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_incoming_stock(
    df_rcv: pd.DataFrame,
    df_sku_master: pd.DataFrame,
    reference_date: pd.Timestamp,
    config: dict[str, Any],
) -> pd.DataFrame:
    """
    Compute incoming stock = POs that are in-transit as of *reference_date*.

    Logic
    -----
    Incoming = PO lines where:
        - PO Create Date  < reference_date          (order already placed)
        - Rcv Date       >= reference_date           (not yet received)
        - Rcv Date        < reference_date + lead_time_window_days

    Args:
        df_rcv:         Receiving data with columns
                        [Outlet, Skuerp, PO Number, PO Create Date, Rcv Date, Rcv Qty, ...].
        df_sku_master:  SKU master used to map Skuerp → aggregation keys (e.g. Category).
        reference_date: The "as-of" date for the snapshot (e.g. start of forecast week).
        config:         Pipeline config dict. Required keys:
                            aggregation_keys       – list[str], e.g. ["Category"]
                            lead_time_window_days  – int, e.g. 60

    Returns:
        DataFrame with columns [*aggregation_keys, incoming_qty].
        Every unique combination that exists in the filtered SKU master is
        represented; categories with no in-transit POs receive incoming_qty = 0.
    """
    aggregation_keys: list[str] = config["aggregation_keys"]
    window_days: int = config["lead_time_window_days"]

    window_end = reference_date + pd.Timedelta(days=window_days)

    print(f"\n[compute_incoming_stock]")
    print(f"  Reference date : {reference_date.date()}")
    print(f"  Window end     : {window_end.date()}  ({window_days}d lead-time window)")

    df = _prepare_rcv(df_rcv, df_sku_master, aggregation_keys)

    # --- apply in-transit filter ------------------------------------------
    mask = (
        (df["PO Create Date"] < reference_date)
        & (df["Rcv Date"] >= reference_date)
        & (df["Rcv Date"] < window_end)
    )
    in_transit = df[mask]

    print(f"  In-transit POs : {in_transit['PO Number'].nunique():,} unique POs")
    print(f"  In-transit rows: {len(in_transit):,}")
    print(f"  Total incoming : {in_transit['Rcv Qty'].sum():,.0f} units")

    # --- aggregate to configured keys -------------------------------------
    if in_transit.empty:
        agg = pd.DataFrame(columns=aggregation_keys + ["incoming_qty"])
    else:
        agg = (
            in_transit
            .groupby(aggregation_keys, as_index=False)["Rcv Qty"]
            .sum()
            .rename(columns={"Rcv Qty": "incoming_qty"})
        )

    # --- ensure all known aggregation-key values are present (fill 0) ----
    all_keys = (
        df_sku_master[aggregation_keys]
        .drop_duplicates()
        .dropna()
    )
    result = (
        all_keys
        .merge(agg, on=aggregation_keys, how="left")
        .assign(incoming_qty=lambda x: x["incoming_qty"].fillna(0).astype(int))
        .reset_index(drop=True)
    )

    return result


def compute_incoming_stock_by_week(
    df_rcv: pd.DataFrame,
    df_sku_master: pd.DataFrame,
    forecast_weeks: list[pd.Timestamp],
    config: dict[str, Any],
) -> pd.DataFrame:
    """
    Compute incoming stock for each week in *forecast_weeks*.

    Args:
        df_rcv:          Receiving data (same schema as ``compute_incoming_stock``).
        df_sku_master:   SKU master for aggregation key mapping.
        forecast_weeks:  Ordered list of week-start ``pd.Timestamp`` values.
        config:          Pipeline config dict. Required keys (in addition to those for
                         ``compute_incoming_stock``):
                             time_key – str, name of the week column in the output
                                        (default "week_start_date")

    Returns:
        DataFrame with columns [*aggregation_keys, time_key, incoming_qty],
        sorted by time_key then aggregation_keys.
    """
    aggregation_keys: list[str] = config["aggregation_keys"]
    time_key: str = config.get("time_key", "week_start_date")

    print(f"\n[compute_incoming_stock_by_week]")
    print(f"  Weeks          : {len(forecast_weeks)}  "
          f"({forecast_weeks[0].date()} → {forecast_weeks[-1].date()})")

    frames: list[pd.DataFrame] = []
    for week in forecast_weeks:
        week_df = compute_incoming_stock(
            df_rcv=df_rcv,
            df_sku_master=df_sku_master,
            reference_date=week,
            config=config,
        )
        week_df[time_key] = week
        frames.append(week_df)

    result = (
        pd.concat(frames, ignore_index=True)
        [[*aggregation_keys, time_key, "incoming_qty"]]
        .sort_values([time_key, *aggregation_keys])
        .reset_index(drop=True)
    )

    print(f"\n[compute_incoming_stock_by_week] Done — output shape: {result.shape}")
    return result


def validate_incoming_sample(
    df_rcv: pd.DataFrame,
    reference_date: pd.Timestamp,
    config: dict[str, Any],
    n_samples: int = 5,
) -> None:
    """
    Print a sample of PO lines that qualify as 'incoming' for manual verification.

    Displays: PO Number, Skuerp, PO Create Date, Rcv Date, Rcv Qty, lead_time_days.

    Args:
        df_rcv:         Receiving data.
        reference_date: The "as-of" date to evaluate.
        config:         Pipeline config dict with lead_time_window_days.
        n_samples:      Number of sample rows to display.
    """
    window_days: int = config["lead_time_window_days"]
    window_end = reference_date + pd.Timedelta(days=window_days)

    df = df_rcv.copy()
    df["PO Create Date"] = pd.to_datetime(df["PO Create Date"], errors="coerce")
    df["Rcv Date"] = pd.to_datetime(df["Rcv Date"], errors="coerce")
    df["Rcv Qty"] = pd.to_numeric(df["Rcv Qty"], errors="coerce").fillna(0)
    df = df.dropna(subset=["PO Create Date", "Rcv Date"])

    mask = (
        (df["PO Create Date"] < reference_date)
        & (df["Rcv Date"] >= reference_date)
        & (df["Rcv Date"] < window_end)
    )
    sample = df[mask].copy()
    sample["lead_time_days"] = (sample["Rcv Date"] - sample["PO Create Date"]).dt.days

    display_cols = [
        "PO Number", "Skuerp", "PO Create Date", "Rcv Date", "Rcv Qty", "lead_time_days",
    ]
    available_cols = [c for c in display_cols if c in sample.columns]

    print(f"\n[validate_incoming_sample]  reference_date={reference_date.date()}")
    print(f"  Total qualifying rows : {len(sample):,}")
    print(f"  Showing {min(n_samples, len(sample))} random samples:\n")
    if sample.empty:
        print("  (no qualifying rows found)")
    else:
        print(sample[available_cols].sample(min(n_samples, len(sample))).to_string(index=False))
