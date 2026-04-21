"""
order_quantity.py
-----------------
Order quantity computation pipeline.

Computes monthly order recommendations using the formula::

    Order Qty = max(0, Net Demand − On-Hand Stock − Incoming Stock − GTI Stock)

where ``Net Demand = Forecasted Demand × (1 + safety_stock_pct)``.

The aggregation level is fully configurable via ``aggregation_keys`` in the
pipeline config (e.g. ``["Category", "Outlet"]``, ``["Category", "Brand"]``).

Pipeline stages
~~~~~~~~~~~~~~~
1. **Data Loading**         – ``load_and_validate_data()``
2. **On-Hand Aggregation**  – ``aggregate_on_hand_stock()``
3. **Incoming Aggregation** – ``aggregate_incoming_stock()``
4. **GTI Aggregation**      – ``aggregate_gti_stock()``
5. **Order Computation**    – ``compute_order_quantity()``  (MOH-driven)
6. **Report Generation**    – ``generate_order_report()``
7. **MOH Summary**          – ``compute_moh_summary()``
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Default config
# ---------------------------------------------------------------------------

DEFAULT_PIPELINE_CONFIG: dict[str, Any] = {
    "aggregation_keys": ["Category", "Outlet"],
    "time_grain": "W-SUN",
    "time_key": "week_start",
    "forecast_horizon_weeks": None,
    "safety_stock_pct": 0.0,
    "reference_date": None,
    "moh_target": 6,
    "overstocked_threshold": 9,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_csv_robust(path: str, **kwargs) -> pd.DataFrame:
    """Read a CSV trying multiple encodings until one succeeds."""
    for enc in ("utf-8", "utf-8-sig", "utf-16", "latin1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"Could not decode {path} with any known encoding.")


# ---------------------------------------------------------------------------
# 1. Data Loading & Validation
# ---------------------------------------------------------------------------

def load_and_validate_data(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Load all pipeline data sources and perform basic validation.

    Args:
        config: Pipeline config dict.  Must contain a ``"paths"`` key with
            sub-keys: ``forecast``, ``cs``, ``receiving``, ``gti``,
            ``sku_master``.

    Returns:
        dict with keys ``'forecast'``, ``'cs'``, ``'receiving'``, ``'gti'``,
        ``'sku_master'``.
    """
    paths = config["paths"]

    # ── Forecast ──────────────────────────────────────────────────────────
    df_forecast = pd.read_csv(paths["forecast"])
    df_forecast = (
        df_forecast[["Week Start", "Category", "Outlet", "actual_qty", "predicted_order_qty"]]
        .rename(columns={
            "Week Start":          "week_start",
            "predicted_order_qty": "predicted_qty",
        })
    )
    df_forecast["week_start"] = pd.to_datetime(df_forecast["week_start"])
    assert not df_forecast["predicted_qty"].isna().any(), "forecast: null predicted_qty found"

    # ── Closing Stock (on-hand) ───────────────────────────────────────────
    df_cs = _read_csv_robust(paths["cs"], on_bad_lines="skip", dtype={"CS Qty": "float64"})
    required_cs = {"Outlet", "Skuerp", "CS Date", "CS Qty"}
    assert required_cs.issubset(df_cs.columns), (
        f"cs: missing columns {required_cs - set(df_cs.columns)}"
    )
    df_cs["CS Date"] = pd.to_datetime(df_cs["CS Date"])
    df_cs["CS Qty"] = pd.to_numeric(df_cs["CS Qty"], errors="coerce").fillna(0)

    # ── Receiving (incoming stock) ────────────────────────────────────────
    df_rcv = _read_csv_robust(paths["receiving"], on_bad_lines="skip", dtype={"Rcv Qty": "float64"})
    required_rcv = {"Outlet", "Skuerp", "PO Create Date", "Rcv Date", "Rcv Qty"}
    assert required_rcv.issubset(df_rcv.columns), (
        f"receiving: missing columns {required_rcv - set(df_rcv.columns)}"
    )
    df_rcv["PO Create Date"] = pd.to_datetime(df_rcv["PO Create Date"])
    df_rcv["Rcv Date"]       = pd.to_datetime(df_rcv["Rcv Date"], errors="coerce")
    df_rcv["Rcv Qty"]        = pd.to_numeric(df_rcv["Rcv Qty"], errors="coerce").fillna(0)

    # ── GTI (Good To Issue) ──────────────────────────────────────────────
    df_gti = _read_csv_robust(paths["gti"], on_bad_lines="skip", dtype={"GTI Qty": "float64"})
    required_gti = {"Outlet", "Skuerp", "GTI Date", "GTI Qty"}
    assert required_gti.issubset(df_gti.columns), (
        f"gti: missing columns {required_gti - set(df_gti.columns)}"
    )
    df_gti["GTI Date"] = pd.to_datetime(df_gti["GTI Date"])
    df_gti["GTI Qty"]  = pd.to_numeric(df_gti["GTI Qty"], errors="coerce").fillna(0)

    # ── SKU Master ────────────────────────────────────────────────────────
    df_sku = _read_csv_robust(paths["sku_master"], on_bad_lines="skip")
    required_sku = {"Skuerp", "Category", "Brand", "Division", "Gender", "Subcate"}
    assert required_sku.issubset(df_sku.columns), (
        f"sku_master: missing columns {required_sku - set(df_sku.columns)}"
    )
    df_sku = df_sku.drop_duplicates(subset="Skuerp")

    datasets = {
        "forecast":   df_forecast,
        "cs":         df_cs,
        "receiving":  df_rcv,
        "gti":        df_gti,
        "sku_master": df_sku,
    }

    print("\nDATA LOADING SUMMARY")
    print("=" * 60)
    for name, df in datasets.items():
        print(f"  {name:<12s}: {str(df.shape):>18s} | cols: {df.columns.tolist()[:5]}")
    print("=" * 60)

    return datasets


# ---------------------------------------------------------------------------
# 2. On-Hand Stock Aggregation
# ---------------------------------------------------------------------------

def aggregate_on_hand_stock(
    df_cs: pd.DataFrame,
    df_sku_master: pd.DataFrame,
    forecast_weeks: pd.DatetimeIndex,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Aggregate on-hand (closing stock) to the configured aggregation level.

    CS data is a monthly snapshot.  For each forecast week we take the most
    recent monthly snapshot that falls on-or-before that week start date,
    then aggregate to the configured keys.

    Args:
        df_cs: Closing stock DataFrame (Outlet x Skuerp x CS Date x CS Qty).
        df_sku_master: SKU master with dimension columns.
        forecast_weeks: DatetimeIndex of unique week_start dates in the forecast.
        config: Pipeline config dict with ``aggregation_keys`` and ``time_key``.

    Returns:
        DataFrame with columns ``[*aggregation_keys, time_key, 'on_hand_qty']``.
    """
    agg_keys = config["aggregation_keys"]
    time_key = config["time_key"]

    sku_dim_cols = [c for c in agg_keys if c not in ("Outlet", "Skuerp")]

    df = df_cs.merge(
        df_sku_master[["Skuerp"] + sku_dim_cols].drop_duplicates(),
        on="Skuerp",
        how="left",
    )

    available_agg_keys = [k for k in agg_keys if k in df.columns]
    group_keys_with_date = available_agg_keys + ["CS Date"]

    monthly_agg = (
        df.groupby(group_keys_with_date, as_index=False)["CS Qty"]
        .sum()
        .rename(columns={"CS Qty": "on_hand_qty"})
    )

    rows: list[pd.DataFrame] = []
    for week in sorted(forecast_weeks):
        valid = monthly_agg[monthly_agg["CS Date"] <= week]
        if valid.empty:
            continue
        latest_idx = valid.groupby(available_agg_keys)["CS Date"].idxmax()
        latest = valid.loc[latest_idx].copy()
        latest[time_key] = week
        rows.append(latest)

    if not rows:
        return pd.DataFrame(columns=available_agg_keys + [time_key, "on_hand_qty"])

    result = (
        pd.concat(rows, ignore_index=True)
        [[*available_agg_keys, time_key, "on_hand_qty"]]
    )
    return result


# ---------------------------------------------------------------------------
# 3. Incoming Stock Aggregation
# ---------------------------------------------------------------------------

def aggregate_incoming_stock(
    df_receiving: pd.DataFrame,
    df_sku_master: pd.DataFrame,
    forecast_weeks: pd.DatetimeIndex,
    config: dict[str, Any],
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate in-transit (not-yet-received) POs to the configured level.

    "In-transit" conditions:

    - ``PO Create Date <= reference_date``  (order already placed)
    - ``Rcv Date > reference_date`` OR ``Rcv Date is null``  (not yet received)

    Qty is assigned to the forecast week that contains ``Rcv Date``, or to
    the EARLIEST forecast week when ``Rcv Date`` is null.

    Args:
        df_receiving: Receiving DataFrame.
        df_sku_master: SKU master with dimension columns.
        forecast_weeks: DatetimeIndex of unique week_start dates.
        config: Pipeline config dict.
        reference_date: Cut-off date.  Defaults to ``max(PO Create Date)``.

    Returns:
        DataFrame with columns ``[*aggregation_keys, time_key, 'incoming_qty']``.
    """
    agg_keys = config["aggregation_keys"]
    time_key = config["time_key"]

    if reference_date is None:
        reference_date = df_receiving["PO Create Date"].max()
    reference_date = pd.Timestamp(reference_date)
    print(f"  Reference date: {reference_date.date()}")

    in_transit = df_receiving[
        (df_receiving["PO Create Date"] <= reference_date)
        & (
            df_receiving["Rcv Date"].isna()
            | (df_receiving["Rcv Date"] > reference_date)
        )
    ].copy()

    print(f"  In-transit PO rows: {len(in_transit):,}  (of {len(df_receiving):,} total)")

    if in_transit.empty:
        sku_dim_cols = [c for c in agg_keys if c not in ("Outlet", "Skuerp")]
        available_agg_keys = [k for k in agg_keys if k in in_transit.columns or k in sku_dim_cols]
        return pd.DataFrame(columns=available_agg_keys + [time_key, "incoming_qty"])

    sorted_weeks = sorted(forecast_weeks)
    earliest_week = sorted_weeks[0]

    def assign_week(rcv_date: pd.Timestamp) -> pd.Timestamp:
        if pd.isna(rcv_date):
            return earliest_week
        matching = [w for w in sorted_weeks if w <= rcv_date]
        if matching:
            return matching[-1]
        return earliest_week

    in_transit[time_key] = in_transit["Rcv Date"].apply(assign_week)

    sku_dim_cols = [c for c in agg_keys if c not in ("Outlet", "Skuerp")]
    if sku_dim_cols:
        in_transit = in_transit.merge(
            df_sku_master[["Skuerp"] + sku_dim_cols].drop_duplicates(),
            on="Skuerp",
            how="left",
        )

    available_agg_keys = [k for k in agg_keys if k in in_transit.columns]
    group_cols = available_agg_keys + [time_key]

    result = (
        in_transit.groupby(group_cols, as_index=False)["Rcv Qty"]
        .sum()
        .rename(columns={"Rcv Qty": "incoming_qty"})
    )

    return result


# ---------------------------------------------------------------------------
# 4. GTI (Good To Issue) Aggregation
# ---------------------------------------------------------------------------

def aggregate_gti_stock(
    df_gti: pd.DataFrame,
    df_sku_master: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Aggregate GTI (Good To Issue) stock to the configured aggregation level.

    GTI represents stock issued from the warehouse and physically in transit
    to the outlet.

    Args:
        df_gti: GTI DataFrame with columns
            ``[Outlet, Skuerp, GTI Date, GTI Qty]``.
        df_sku_master: SKU master with dimension columns.
        config: Pipeline config dict.

    Returns:
        DataFrame with columns ``[*aggregation_keys, 'order_month', 'gti_qty']``.
    """
    agg_keys = config["aggregation_keys"]

    sku_dim_cols = [c for c in agg_keys if c not in ("Outlet", "Skuerp")]
    df = df_gti.copy()
    if sku_dim_cols:
        df = df.merge(
            df_sku_master[["Skuerp"] + sku_dim_cols].drop_duplicates(),
            on="Skuerp",
            how="left",
        )

    available_agg_keys = [k for k in agg_keys if k in df.columns]
    df["order_month"] = df["GTI Date"].dt.to_period("M")

    result = (
        df.groupby(available_agg_keys + ["order_month"], as_index=False)["GTI Qty"]
        .sum()
        .rename(columns={"GTI Qty": "gti_qty"})
    )
    return result


# ---------------------------------------------------------------------------
# 5. Order Quantity Calculation
# ---------------------------------------------------------------------------


def _build_reasoning(row: pd.Series, moh_target: int, overstocked_threshold: int) -> str:
    """Build a human-readable reasoning string for each order row."""
    moh = row.get("MOH")
    urgency = row["urgency"]

    if urgency == "overstock":
        return (
            f"Over-stocked (MOH={moh}). On-hand {row['on_hand_qty']:.0f} covers "
            f">{overstocked_threshold} months of demand. Hold orders and review."
        )
    if urgency == "healthy":
        return (
            f"Stock healthy (MOH={moh}). On-hand {row['on_hand_qty']:.0f} + "
            f"incoming {row['incoming_qty']:.0f} covers demand. No action needed."
        )
    if row["order_qty"] == 0:
        return "No order needed this cycle."

    reasoning = (
        f"Order {row['order_qty']:.0f} units to reach {moh_target}-month cover. "
        f"Current MOH={'N/A' if pd.isna(moh) else moh}. "
        f"Urgency: {urgency}."
    )
    if row.get("split_order"):
        reasoning += f" {row['split_details']}."
    return reasoning


def compute_order_quantity(
    df_forecast: pd.DataFrame,
    df_on_hand: pd.DataFrame,
    df_incoming: pd.DataFrame,
    config: dict[str, Any],
    df_gti: pd.DataFrame | None = None,
    hist_stats_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge forecast with stock data and compute MOH-driven monthly orders.

    Aggregates weekly forecast and incoming stock to monthly totals before
    comparing against monthly closing stock snapshots.  MOH (Month on Hand)
    is the primary ordering trigger:

    - MOH < ``moh_target`` → order to top up to target months of cover
    - MOH ``moh_target``–``overstocked_threshold`` → healthy, no order
    - MOH > ``overstocked_threshold`` → overstock flag, no order

    Formula::

        net_demand   = predicted_qty * (1 + safety_stock_pct)
        MOH          = on_hand_qty / net_demand
        target_stock = net_demand * moh_target
        order_qty    = max(0, target_stock - on_hand - incoming - gti)   [when MOH < target]

    Args:
        df_forecast: Weekly forecast ``[*agg_keys, time_key, 'predicted_qty']``.
        df_on_hand:  On-hand stock   ``[*agg_keys, time_key, 'on_hand_qty']``.
        df_incoming: Incoming stock   ``[*agg_keys, time_key, 'incoming_qty']``.
        config: Pipeline config dict (keys: ``moh_target``, ``overstocked_threshold``,
            ``safety_stock_pct``, ``aggregation_keys``, ``time_key``).
        df_gti: Optional GTI stock ``[*agg_keys, 'order_month', 'gti_qty']``.
        hist_stats_df: Optional historical stats with ``hist_mean`` column
            for split-order logic.

    Returns:
        DataFrame with columns: ``predicted_qty``, ``on_hand_qty``,
        ``incoming_qty``, ``gti_qty``, ``net_demand``, ``MOH``,
        ``target_stock``, ``order_qty``, ``urgency``, ``timing``,
        ``order_flag``, ``split_order``, ``split_details``, ``reasoning``.
    """
    agg_keys         = config["aggregation_keys"]
    time_key         = config["time_key"]
    safety_stock_pct = float(config.get("safety_stock_pct", 0.0))
    horizon          = config.get("forecast_horizon_weeks")

    # --- 1. Prepare forecast -------------------------------------------------
    df_fc = df_forecast.copy()
    if "week_start" in df_fc.columns and time_key not in df_fc.columns:
        df_fc = df_fc.rename(columns={"week_start": time_key})

    if horizon is not None:
        sorted_weeks = sorted(df_fc[time_key].unique())
        keep_weeks = sorted_weeks[:horizon]
        df_fc = df_fc[df_fc[time_key].isin(keep_weeks)]

    # --- 2. Add order_month to all DataFrames --------------------------------
    df_fc["order_month"]       = df_fc[time_key].dt.to_period("M")
    df_on_hand["order_month"]  = df_on_hand[time_key].dt.to_period("M")
    df_incoming["order_month"] = df_incoming[time_key].dt.to_period("M")

    # --- 3. Aggregate forecast: weekly → monthly sum -------------------------
    monthly_fc = (
        df_fc
        .groupby(agg_keys + ["order_month"], as_index=False)["predicted_qty"]
        .sum()
    )

    # --- 4. Aggregate on-hand: take LATEST snapshot per month ----------------
    monthly_oh = (
        df_on_hand
        .sort_values(time_key)
        .groupby(agg_keys + ["order_month"], as_index=False)["on_hand_qty"]
        .last()
    )

    # --- 5. Aggregate incoming: weekly → monthly sum -------------------------
    monthly_inc = (
        df_incoming
        .groupby(agg_keys + ["order_month"], as_index=False)["incoming_qty"]
        .sum()
    )

    # --- 6. Merge (forecast is the base — missing stock = 0) -----------------
    merge_keys = agg_keys + ["order_month"]
    df = monthly_fc.merge(monthly_oh, on=merge_keys, how="left")
    df = df.merge(monthly_inc,        on=merge_keys, how="left")

    df["on_hand_qty"]  = df["on_hand_qty"].fillna(0)
    df["incoming_qty"] = df["incoming_qty"].fillna(0)

    # --- 7. Merge GTI if provided --------------------------------------------
    if df_gti is not None and not df_gti.empty:
        df = df.merge(df_gti, on=merge_keys, how="left")
        df["gti_qty"] = df["gti_qty"].fillna(0)
    else:
        df["gti_qty"] = 0

    # --- 8. MOH-driven order quantity ----------------------------------------
    moh_target            = int(config.get("moh_target", 6))
    overstocked_threshold = int(config.get("overstocked_threshold", 9))

    df["net_demand"] = df["predicted_qty"] * (1 + safety_stock_pct)

    # MOH = on_hand / monthly demand (guard zero-demand)
    df["MOH"] = (
        df["on_hand_qty"]
        / df["net_demand"].replace(0, float("nan"))
    ).round(1)

    # Target stock = demand × MOH target
    df["target_stock"] = (df["net_demand"] * moh_target).round().astype(int)

    # Order only when MOH < target; healthy/overstock rows get 0
    needs_order = df["MOH"].isna() | (df["MOH"] < moh_target)
    df["order_qty"] = np.where(
        needs_order,
        (df["target_stock"] - df["on_hand_qty"] - df["incoming_qty"] - df["gti_qty"])
        .clip(lower=0),
        0,
    ).round().astype(int)

    # --- 9. Urgency classification (by MOH) ----------------------------------
    conditions_urg = [
        (df["MOH"] < 1) & (df["incoming_qty"] + df["gti_qty"] == 0),
        df["MOH"] < 2,
        df["MOH"] < 4,
        needs_order,                       # MOH < target but >= 4
        (df["MOH"] >= moh_target) & (df["MOH"] <= overstocked_threshold),
        df["MOH"] > overstocked_threshold,
    ]
    df["urgency"] = np.select(
        conditions_urg,
        ["critical", "high", "medium", "low", "healthy", "overstock"],
        default="medium",
    )

    # --- 10. Timing -----------------------------------------------------------
    df["timing"] = df["urgency"].map({
        "critical": "order_now",
        "high":     "order_now",
        "medium":   "order_this_cycle",
        "low":      "order_this_cycle",
        "healthy":  "no_order",
        "overstock": "no_order",
    })

    # --- 11. Order flag -------------------------------------------------------
    df["order_flag"] = np.select(
        [needs_order, df["MOH"] > overstocked_threshold],
        ["\U0001f534 ORDER", "\u26a0\ufe0f OVER"],
        default="\u2705 OK",
    )

    # --- 12. Split order (optional — requires historical stats) ---------------
    if hist_stats_df is not None and not hist_stats_df.empty:
        hist_merge_keys = [k for k in agg_keys if k in hist_stats_df.columns]
        if "hist_mean" in hist_stats_df.columns and hist_merge_keys:
            df = df.merge(
                hist_stats_df[hist_merge_keys + ["hist_mean"]].drop_duplicates(),
                on=hist_merge_keys,
                how="left",
            )
        else:
            df["hist_mean"] = np.nan
    else:
        df["hist_mean"] = np.nan

    df["split_order"] = (
        df["hist_mean"].notna()
        & (df["hist_mean"] > 0)
        & (df["order_qty"] > 2 * df["hist_mean"])
    )
    df["split_details"] = np.where(
        df["split_order"],
        df["order_qty"].apply(
            lambda q: f"Split into 2 deliveries of ~{int(q / 2)} units, 1 month apart"
        ),
        None,
    )

    # --- 13. Reasoning --------------------------------------------------------
    df["reasoning"] = df.apply(
        lambda row: _build_reasoning(row, moh_target, overstocked_threshold),
        axis=1,
    )

    return df


# ---------------------------------------------------------------------------
# 6. Report Generation
# ---------------------------------------------------------------------------

def generate_order_report(
    df_orders: pd.DataFrame,
    config: dict[str, Any],
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Format order recommendations into a business-ready report.

    Args:
        df_orders: Output of ``compute_order_quantity()``.
        config: Pipeline config dict.
        output_path: If provided, saves CSV to this path.

    Returns:
        Formatted DataFrame sorted by ``order_qty`` descending.
    """
    agg_keys = config["aggregation_keys"]

    report_cols = (
        agg_keys
        + ["order_month", "predicted_qty", "on_hand_qty", "incoming_qty", "gti_qty",
           "net_demand", "MOH", "target_stock", "order_qty", "urgency", "timing",
           "order_flag", "split_order", "split_details", "reasoning"]
    )
    report_cols = [c for c in report_cols if c in df_orders.columns]

    report = (
        df_orders[report_cols]
        .sort_values("order_qty", ascending=False)
        .reset_index(drop=True)
    )

    if output_path is not None:
        report.to_csv(output_path, index=False)
        print(f"✓ Saved order report → {output_path}")

    return report


# ---------------------------------------------------------------------------
# 7. MOH Summary
# ---------------------------------------------------------------------------

def compute_moh_summary(df_orders: pd.DataFrame) -> dict[str, Any]:
    """Return a summary of the MOH-driven order recommendations.

    ``compute_order_quantity()`` computes MOH, urgency, timing, and order
    flags inline.  This helper produces a concise summary for logging or
    display.

    Args:
        df_orders: Output of ``compute_order_quantity()``.

    Returns:
        dict with keys: ``total_rows``, ``needs_order``, ``healthy``,
        ``overstock``, ``total_order_qty``, ``urgency_counts``,
        ``timing_counts``.
    """
    return {
        "total_rows":      len(df_orders),
        "needs_order":     int((df_orders["order_flag"] == "🔴 ORDER").sum()),
        "healthy":         int((df_orders["order_flag"] == "✅ OK").sum()),
        "overstock":       int((df_orders["order_flag"] == "⚠️ OVER").sum()),
        "total_order_qty": int(df_orders["order_qty"].sum()),
        "urgency_counts":  df_orders["urgency"].value_counts().to_dict(),
        "timing_counts":   df_orders["timing"].value_counts().to_dict(),
    }


# ---------------------------------------------------------------------------
# Full pipeline runner
# ---------------------------------------------------------------------------

def run_order_quantity_pipeline(
    config: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Execute the full order quantity pipeline end-to-end.

    Args:
        config: Pipeline config dict.  Must include a ``"paths"`` key with
            sub-keys: ``forecast``, ``cs``, ``receiving``, ``gti``,
            ``sku_master``.

    Returns:
        dict with keys:

        - ``"datasets"`` — raw loaded DataFrames
        - ``"on_hand"``  — aggregated on-hand stock
        - ``"incoming"`` — aggregated incoming stock
        - ``"gti"``      — aggregated GTI stock
        - ``"orders"``      — order quantity DataFrame (with MOH, urgency, timing)
        - ``"report"``      — formatted order report
        - ``"moh_summary"`` — MOH summary dict (counts and totals)
    """
    # 1. Load
    datasets = load_and_validate_data(config)

    # 2. Forecast weeks
    forecast_weeks = pd.DatetimeIndex(datasets["forecast"]["week_start"].unique())

    # 3. Aggregate stocks
    df_on_hand = aggregate_on_hand_stock(
        df_cs=datasets["cs"],
        df_sku_master=datasets["sku_master"],
        forecast_weeks=forecast_weeks,
        config=config,
    )

    ref_date = config.get("reference_date") or datasets["receiving"]["PO Create Date"].max()

    df_incoming = aggregate_incoming_stock(
        df_receiving=datasets["receiving"],
        df_sku_master=datasets["sku_master"],
        forecast_weeks=forecast_weeks,
        config=config,
        reference_date=ref_date,
    )

    df_gti = aggregate_gti_stock(
        df_gti=datasets["gti"],
        df_sku_master=datasets["sku_master"],
        config=config,
    )

    # 4. Compute orders
    df_orders = compute_order_quantity(
        df_forecast=datasets["forecast"],
        df_on_hand=df_on_hand,
        df_incoming=df_incoming,
        config=config,
        df_gti=df_gti,
    )

    # 5. Report
    report = generate_order_report(df_orders=df_orders, config=config)

    # 6. MOH summary
    moh_summary = compute_moh_summary(df_orders)

    return {
        "datasets":    datasets,
        "on_hand":     df_on_hand,
        "incoming":    df_incoming,
        "gti":         df_gti,
        "orders":      df_orders,
        "report":      report,
        "moh_summary": moh_summary,
    }
