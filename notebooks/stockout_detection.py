"""
Stockout Detection & Demand Imputation for Al-Ikhsan Demand Forecasting
========================================================================
Detects stockout periods in historical sales data and imputes suppressed demand
to correct for stockout bias before training an ML forecasting model.

Dataset : Al-Ikhsan v2 (Adidas POC)
Granularity: Daily, per SKU (Skuerp), per Store (Outlet)

Performance note
~~~~~~~~~~~~~~~~
With ~684K unique SKU-store pairs and ~1.9M transaction rows, expanding every
pair to a contiguous daily grid produces ~25M rows which exceeds memory on
most workstations.  This script processes data **store-by-store** so peak
memory stays at ~29K rows per store (234 stores), then concatenates results.
"""

import warnings
import gc
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
plt.style.use("seaborn-v0_8-whitegrid")

# === CONFIGURATION ====================================================
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "dataset" / "v2"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Minimum distinct sale-days for a SKU-store pair to be analysed.
MIN_SALE_DAYS = 14

# ------ Signal B tuning ------
# Minimum rolling-7-day-avg to count as "recent active demand".
# 0.15 ≈ ~1 sale/week; avoids flagging normal gaps for sporadic sellers.
SIGNAL_B_MIN_ROLLING_AVG = 0.15

# ------ Signal C tuning ------
# Base consecutive-zero-days threshold.
CONSEC_ZERO_THRESHOLD = 14
# Adaptive mode: per-pair threshold = max(CONSEC_ZERO_THRESHOLD,
#   2 × median inter-purchase gap).  Respects each item's natural cadence.
SIGNAL_C_ADAPTIVE = True

# ------ Signal D tuning ------
# Post-replenishment spike multiplier (sales > X × prior-7d avg).
SPIKE_MULTIPLIER = 2.0

# ------ General ------
ROLLING_WINDOW     = 7   # rolling averages lookback (days)
IMPUTATION_WINDOW  = 14  # donor window for demand imputation (days)


# ======================================================================
# === SECTION 1: LOAD & VALIDATE =======================================
# ======================================================================

def load_sales(path: Path) -> pd.DataFrame:
    """Load the sales CSV and standardise column names / types."""
    df = pd.read_csv(path)
    df.rename(columns={
        "Outlet":      "store_id",
        "Skuerp":      "sku_id",
        "Sales Date":  "date",
        "Sales Qty":   "units_sold",
        "Sales Amount": "sales_amount",
        "Gross Amount": "gross_amount",
    }, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    # Downcast to save memory
    df["units_sold"]    = pd.to_numeric(df["units_sold"], downcast="float")
    df["sales_amount"]  = pd.to_numeric(df["sales_amount"], downcast="float")
    df["gross_amount"]  = pd.to_numeric(df["gross_amount"], downcast="float")
    return df


def load_receiving(path: Path) -> pd.DataFrame:
    """Load replenishment CSV and standardise column names."""
    df = pd.read_csv(path)
    df.rename(columns={
        "Outlet":   "store_id",
        "Skuerp":   "sku_id",
        "Rcv Date": "replenishment_date",
        "Rcv Qty":  "units_received",
    }, inplace=True)
    df["replenishment_date"] = pd.to_datetime(df["replenishment_date"])
    return df[["store_id", "sku_id", "replenishment_date", "units_received"]]


def load_sku_master(path: Path) -> pd.DataFrame:
    """Load SKU master for brand / category enrichment."""
    df = pd.read_csv(path, encoding="latin1", on_bad_lines="skip")
    df.rename(columns={
        "Skuerp":   "sku_id",
        "Brand":    "brand",
        "Category": "sport_category",
        "Division": "division",
    }, inplace=True)
    return df[["sku_id", "brand", "sport_category", "division"]].drop_duplicates("sku_id")


def validate_data(df: pd.DataFrame) -> None:
    """Print data-quality diagnostics for the raw sales DataFrame."""
    print("=" * 70)
    print("SECTION 1: DATA VALIDATION")
    print("=" * 70)
    print(f"  Total rows            : {len(df):,}")
    print(f"  Date range            : {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"  Unique SKUs           : {df['sku_id'].nunique():,}")
    print(f"  Unique stores         : {df['store_id'].nunique():,}")

    for col in ["units_sold", "date"]:
        n = df[col].isna().sum()
        print(f"  Missing {col:15s}: {n:,} ({n / len(df) * 100:.2f}%)")

    if "stock_on_hand" in df.columns:
        n = df["stock_on_hand"].isna().sum()
        if n == len(df):
            print("  WARNING: stock_on_hand is entirely NaN -- Signal A SKIPPED")
        else:
            print(f"  Missing stock_on_hand : {n:,}")
    else:
        print("  WARNING: stock_on_hand column NOT present -- Signal A SKIPPED")

    dups = df.duplicated(subset=["date", "sku_id", "store_id"], keep=False).sum()
    print(f"  Duplicate (date,sku,store) rows: {dups:,}")
    print()


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction-level sales to daily SKU-store level."""
    return (
        df.groupby(["store_id", "sku_id", "date"], as_index=False)
          .agg(units_sold=("units_sold", "sum"),
               sales_amount=("sales_amount", "sum"))
    )


# ======================================================================
# === SECTION 2 + 3 + 4 + 5: PER-STORE PROCESSING =====================
# ======================================================================

def _expand_store_grid(store_daily: pd.DataFrame) -> tuple:
    """
    For one store, expand eligible SKU-store pairs to a contiguous daily grid.
    Returns (expanded_df, ineligible_daily_df).
    """
    pair_stats = (
        store_daily.groupby("sku_id")["date"]
        .agg(first_date="min", last_date="max", n_sale_days="nunique")
        .reset_index()
    )
    eligible = pair_stats[pair_stats["n_sale_days"] >= MIN_SALE_DAYS]
    ineligible_skus = set(pair_stats.loc[pair_stats["n_sale_days"] < MIN_SALE_DAYS, "sku_id"])

    if len(eligible) == 0:
        inelig = store_daily.copy()
        inelig["insufficient_history"] = True
        return pd.DataFrame(), inelig

    grids = []
    store_id = store_daily["store_id"].iloc[0]
    for _, row in eligible.iterrows():
        dates = pd.date_range(row["first_date"], row["last_date"], freq="D")
        grids.append(pd.DataFrame({
            "store_id": store_id,
            "sku_id":   row["sku_id"],
            "date":     dates,
        }))
    grid = pd.concat(grids, ignore_index=True)

    merged = grid.merge(store_daily[["sku_id", "date", "units_sold", "sales_amount"]],
                        on=["sku_id", "date"], how="left")
    merged["units_sold"]    = merged["units_sold"].fillna(0.0)
    merged["sales_amount"]  = merged["sales_amount"].fillna(0.0)
    merged["insufficient_history"] = False

    # Ineligible
    inelig = store_daily[store_daily["sku_id"].isin(ineligible_skus)].copy()
    inelig["insufficient_history"] = True

    return merged, inelig


def _detect_signals(df: pd.DataFrame, recv_store: pd.DataFrame) -> pd.DataFrame:
    """
    Compute stockout signals B, C, D for one store's expanded daily grid.
    Signal A is skipped (stock_on_hand not available in this dataset).
    """
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    n = len(df)

    # --- Signal A (always skipped here) ---
    sig_a = np.zeros(n, dtype=np.int8)

    # --- Signal B: zero sales when rolling-7d avg >= threshold ---
    rolling_avg = (
        df.groupby("sku_id")["units_sold"]
          .transform(lambda x: x.shift(1)
                                .rolling(ROLLING_WINDOW, min_periods=1)
                                .mean())
    )
    sig_b = ((df["units_sold"] == 0) &
             (rolling_avg >= SIGNAL_B_MIN_ROLLING_AVG)).values.astype(np.int8)
    del rolling_avg

    # --- Signal C: consecutive-zero streak (velocity-adaptive) ---
    is_zero  = (df["units_sold"] == 0).astype(np.int8)
    not_zero = (is_zero == 0)
    cum_grp  = not_zero.groupby(df["sku_id"]).cumsum()
    streak   = is_zero.groupby([df["sku_id"], cum_grp]).cumsum()

    if SIGNAL_C_ADAPTIVE:
        # Per-SKU median inter-purchase gap
        sale_rows = df.loc[df["units_sold"] > 0, ["sku_id", "date"]].sort_values(["sku_id", "date"])
        sale_rows["_gap"] = sale_rows.groupby("sku_id")["date"].diff().dt.days
        med_gap = sale_rows.groupby("sku_id")["_gap"].median().fillna(CONSEC_ZERO_THRESHOLD)
        pair_thresh = med_gap.mul(2).clip(lower=CONSEC_ZERO_THRESHOLD)
        thresh_mapped = df["sku_id"].map(pair_thresh).fillna(CONSEC_ZERO_THRESHOLD)
        sig_c = (streak >= thresh_mapped).values.astype(np.int8)
        del sale_rows, med_gap, pair_thresh, thresh_mapped
    else:
        sig_c = (streak >= CONSEC_ZERO_THRESHOLD).values.astype(np.int8)
    del is_zero, not_zero, cum_grp, streak

    # --- Signal D: post-replenishment spike ---
    sig_d = np.zeros(n, dtype=np.int8)
    if recv_store is not None and len(recv_store) > 0:
        sig_d = _signal_d_store(df, recv_store)

    # --- Combine ---
    df["stockout_flag"] = ((sig_a | sig_b | sig_c | sig_d) > 0).astype(np.int8)
    df.loc[df["insufficient_history"], "stockout_flag"] = 0

    # Signal source (vectorised with numpy)
    a_str = np.where(sig_a > 0, "A", "")
    b_str = np.where(sig_b > 0, "B", "")
    c_str = np.where(sig_c > 0, "C", "")
    d_str = np.where(sig_d > 0, "D", "")
    stacked = np.column_stack([a_str, b_str, c_str, d_str])
    df["stockout_signal_source"] = [",".join(filter(None, r)) for r in stacked]

    return df


def _signal_d_store(df: pd.DataFrame, recv_store: pd.DataFrame) -> np.ndarray:
    """
    Signal D (vectorised): detect post-replenishment spikes and mark the
    preceding zero-sales run as stockout.  Uses backward-fill within each
    SKU group instead of per-row Python loops.
    """
    n = len(df)
    sig_d = np.zeros(n, dtype=np.int8)

    # Daily replenishment per SKU
    recv_daily = (
        recv_store.groupby(["sku_id", "replenishment_date"])["units_received"]
        .sum().reset_index().rename(columns={"replenishment_date": "date"})
    )

    # Merge replenishment day + day-after
    tmp = df[["sku_id", "date", "units_sold"]].copy()
    tmp = tmp.merge(recv_daily, on=["sku_id", "date"], how="left")
    tmp["units_received"] = tmp["units_received"].fillna(0)

    recv_next = recv_daily.copy()
    recv_next["date"] += pd.Timedelta(days=1)
    recv_next.rename(columns={"units_received": "recv_next"}, inplace=True)
    tmp = tmp.merge(recv_next, on=["sku_id", "date"], how="left")
    tmp["recv_next"] = tmp["recv_next"].fillna(0)
    tmp["near_rep"] = (tmp["units_received"] > 0) | (tmp["recv_next"] > 0)

    # Rolling avg (prior 7 days)
    ravg = (
        tmp.groupby("sku_id")["units_sold"]
           .transform(lambda x: x.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
    )

    # Spike mask
    spike = tmp["near_rep"] & (tmp["units_sold"] > SPIKE_MULTIPLIER * ravg) & (ravg > 0)
    if not spike.any():
        return sig_d

    # Vectorised backward fill approach:
    # For each SKU group, if a spike exists, mark preceding zero-sales run.
    # Use cummax of "last non-zero position" to bound the backward fill.
    is_zero = (df["units_sold"].values == 0)

    for sku_id in tmp.loc[spike, "sku_id"].unique():
        mask = (tmp["sku_id"] == sku_id).values
        idx = np.where(mask)[0]
        sold = df["units_sold"].values[idx]
        spk = spike.values[idx]

        # For each spike position, walk backward through the numpy array
        spike_pos = np.where(spk)[0]
        for sp in spike_pos:
            j = sp - 1
            while j >= 0 and sold[j] == 0:
                sig_d[idx[j]] = 1
                j -= 1

    return sig_d


def _classify(df: pd.DataFrame) -> pd.DataFrame:
    """Add zero_sales_type: stockout | true_zero | normal_sales."""
    conds = [
        (df["units_sold"] == 0) & (df["stockout_flag"] == 1),
        (df["units_sold"] == 0) & (df["stockout_flag"] == 0),
        df["units_sold"] > 0,
    ]
    df["zero_sales_type"] = np.select(conds,
                                      ["stockout", "true_zero", "normal_sales"],
                                      default="normal_sales")
    return df


def _impute(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute demand for stockout zero-sales rows.  Uses the per-SKU median of
    non-stockout positive sales as the imputed value (fast, vectorised).
    """
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    df["demand_imputed"] = df["units_sold"].astype(float)
    df["is_imputed"] = False

    needs = (df["stockout_flag"] == 1) & (df["units_sold"] == 0) & (~df["insufficient_history"])
    if not needs.any():
        return df

    # Per-SKU median from non-stockout positive-sales days (vectorised)
    donor = df[(df["stockout_flag"] == 0) & (df["units_sold"] > 0)]
    sku_median = donor.groupby("sku_id")["units_sold"].median()

    # Map median onto rows needing imputation
    median_mapped = df.loc[needs, "sku_id"].map(sku_median)
    valid = median_mapped.notna() & (median_mapped > 0)
    fill_idx = median_mapped[valid].index

    df.loc[fill_idx, "demand_imputed"] = median_mapped[valid].values
    df.loc[fill_idx, "is_imputed"] = True

    return df


def process_store(store_id: str, store_daily: pd.DataFrame,
                  recv: pd.DataFrame, sku_master: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline for a single store: expand -> detect -> classify -> impute."""
    # Filter receiving to this store
    recv_store = recv[recv["store_id"] == store_id] if recv is not None else None

    # Expand daily grid
    expanded, inelig = _expand_store_grid(store_daily)

    if len(expanded) == 0 and len(inelig) == 0:
        return pd.DataFrame()

    # Process eligible pairs
    if len(expanded) > 0:
        expanded = _detect_signals(expanded, recv_store)
        expanded = _classify(expanded)
        expanded = _impute(expanded)

    # Handle ineligible pairs
    if len(inelig) > 0:
        inelig["stockout_flag"] = 0
        inelig["stockout_signal_source"] = ""
        inelig["zero_sales_type"] = np.where(inelig["units_sold"] == 0,
                                              "true_zero", "normal_sales")
        inelig["demand_imputed"] = inelig["units_sold"].astype(float)
        inelig["is_imputed"] = False

    result = pd.concat([expanded, inelig], ignore_index=True)

    # Enrich with brand / category
    result = result.merge(sku_master, on="sku_id", how="left")
    return result


# ======================================================================
# === SECTION 6: SUMMARY STATISTICS & EDA ==============================
# ======================================================================
# All summary/EDA/export functions now work with pre-aggregated stats
# computed during store-by-store processing (avoids holding 8M+ rows).

def print_summary_stats(agg: dict) -> None:
    """Print summary tables from pre-aggregated stats."""
    print("=" * 70)
    print("SECTION 5: SUMMARY STATISTICS")
    print("=" * 70)

    # (a) Classification breakdown
    total = agg["total_rows"]
    print("\n  (a) Sales-day classification:")
    for t in ["stockout", "true_zero", "normal_sales"]:
        cnt = agg["class_counts"].get(t, 0)
        pct = cnt / total * 100 if total else 0
        print(f"      {t:15s}: {cnt:>12,} rows  ({pct:5.2f}%)")

    # (b) Top 20 SKUs by stockout days
    top20 = sorted(agg["sku_so"].items(), key=lambda x: -x[1])[:20]
    print("\n  (b) Top 20 SKUs by stockout days:")
    print(f"{'sku_id':>10s}  {'stockout_days':>13s}")
    for sku, days in top20:
        print(f"{sku:>10s}  {days:>13,}")

    # (c) Top 10 store-SKU pairs
    top10 = sorted(agg["pair_so"].items(), key=lambda x: -x[1])[:10]
    print("\n  (c) Top 10 store-SKU pairs by stockout days:")
    print(f"{'store_id':>8s}  {'sku_id':>10s}  {'stockout_days':>13s}")
    for (store, sku), days in top10:
        print(f"{store:>8s}  {sku:>10s}  {days:>13,}")
    print()


def plot_eda(agg: dict) -> None:
    """Generate all EDA charts from pre-aggregated stats."""
    print("  Generating plots ...")

    if agg["total_so"] == 0:
        print("    (no stockout rows — skipping plots)")
        return

    # (d) Bar chart — stockout days by month
    monthly = sorted(agg["monthly_so"].items())
    months = [m for m, _ in monthly]
    counts = [c for _, c in monthly]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(months)), counts, color="#e74c3c", alpha=0.85)
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(months, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Month"); ax.set_ylabel("Stockout Days")
    ax.set_title("Stockout Days by Month")
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "stockout_days_by_month.png", dpi=150)
    plt.close(fig)
    print("    -> stockout_days_by_month.png")

    # (e) Original vs imputed demand by brand / sport_category
    for col, stats_dict in [("brand", agg.get("brand_stats", {})),
                             ("sport_category", agg.get("cat_stats", {}))]:
        if not stats_dict:
            continue
        labels = sorted(stats_dict.keys())
        orig = [stats_dict[k]["sum_orig"] / stats_dict[k]["n"] if stats_dict[k]["n"] else 0 for k in labels]
        imp = [stats_dict[k]["sum_imp"] / stats_dict[k]["n"] if stats_dict[k]["n"] else 0 for k in labels]

        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(len(labels)); w = 0.35
        ax.bar(x - w/2, orig, w, label="Original", color="#3498db")
        ax.bar(x + w/2, imp,  w, label="Imputed",  color="#2ecc71")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Mean Units Sold")
        ax.set_title(f"Original vs Imputed Mean Demand — by {col}")
        ax.legend(); plt.tight_layout()
        fig.savefig(OUTPUT_DIR / f"demand_comparison_{col}.png", dpi=150)
        plt.close(fig)
        print(f"    -> demand_comparison_{col}.png")

    # (f) Heatmap — top-30 stores × month, stockout rate %
    rows = []
    for (store, ym), v in agg["store_month_stats"].items():
        rows.append({"store_id": store, "ym": ym,
                      "total": v["total"], "so": v["so"]})
    sm = pd.DataFrame(rows)
    if len(sm) == 0:
        return
    sm["rate"] = sm["so"] / sm["total"] * 100
    top30 = sm.groupby("store_id")["so"].sum().nlargest(30).index
    piv = (sm[sm["store_id"].isin(top30)]
             .pivot_table(index="store_id", columns="ym", values="rate", fill_value=0))
    piv = piv[sorted(piv.columns)]

    fig, ax = plt.subplots(figsize=(18, 10))
    sns.heatmap(piv, cmap="YlOrRd", linewidths=0.3, ax=ax, annot=False)
    ax.set_title("Stockout Rate (%) — Top 30 Stores × Month")
    ax.set_xlabel("Month"); ax.set_ylabel("Store")
    plt.xticks(fontsize=7, rotation=45, ha="right"); plt.yticks(fontsize=8)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "stockout_heatmap_store_month.png", dpi=150)
    plt.close(fig)
    print("    -> stockout_heatmap_store_month.png")


# ======================================================================
# === SECTION 7: EXPORT ================================================
# ======================================================================

def export_results(agg: dict) -> None:
    """Save Excel summary workbook from pre-aggregated stats."""
    print("=" * 70)
    print("SECTION 6: EXPORT")
    print("=" * 70)

    csv_path = OUTPUT_DIR / "sales_with_stockout_flags.csv"
    print(f"  -> {csv_path}  (written during processing)")

    xlsx_path = OUTPUT_DIR / "stockout_eda_summary.xlsx"

    # Sheet 1 — SKU-level
    sku_rows = []
    for sku, v in agg["sku_agg"].items():
        days, so, sum_imp = v["days"], v["so"], v["sum_imp"]
        rate = so / days * 100 if days else 0
        avg_imp = sum_imp / days if days else 0
        sku_rows.append({"sku_id": sku, "total_days": days,
                          "stockout_days": so,
                          "stockout_rate_pct": round(rate, 2),
                          "avg_imputed_demand": round(avg_imp, 4)})
    sku_s = pd.DataFrame(sku_rows).sort_values("stockout_days", ascending=False)

    # Sheet 2 — Store-level
    store_rows = []
    for store, v in agg["store_agg"].items():
        days, so, sum_imp = v["days"], v["so"], v["sum_imp"]
        rate = so / days * 100 if days else 0
        avg_imp = sum_imp / days if days else 0
        store_rows.append({"store_id": store, "total_days": days,
                            "stockout_days": so,
                            "stockout_rate_pct": round(rate, 2),
                            "avg_imputed_demand": round(avg_imp, 4)})
    str_s = pd.DataFrame(store_rows).sort_values("stockout_days", ascending=False)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        sku_s.to_excel(w, sheet_name="SKU-Level Summary", index=False)
        str_s.to_excel(w, sheet_name="Store-Level Summary", index=False)
    print(f"  -> {xlsx_path}\n")


# ======================================================================
# === SECTION 8: FINAL SUMMARY =========================================
# ======================================================================

def print_final_summary(agg: dict) -> None:
    """Print the final dashboard from pre-aggregated stats."""
    total = agg["total_rows"]
    so_days = agg["total_so"]
    imp_rows = agg["total_imp"]
    coverage = imp_rows / so_days * 100 if so_days else 0
    orig_mean = agg["sum_units"] / total if total else 0
    imp_mean = agg["sum_imp_demand"] / total if total else 0
    lift = (imp_mean - orig_mean) / orig_mean * 100 if orig_mean else 0

    print("=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"  {'Total rows processed':<30s}: {total:>12,}")
    print(f"  {'Stockout days flagged':<30s}: {so_days:>12,}")
    print(f"  {'Imputation coverage %':<30s}: {coverage:>11.2f}%")
    print(f"  {'Original mean units_sold':<30s}: {orig_mean:>12.4f}")
    print(f"  {'Imputed mean demand':<30s}: {imp_mean:>12.4f}")
    print(f"  {'Estimated demand lift %':<30s}: {lift:>11.2f}%")
    print("=" * 70)


# ======================================================================
# === MAIN =============================================================
# ======================================================================

def main():
    """Orchestrate the full stockout detection and imputation pipeline."""
    from collections import Counter, defaultdict

    # ---- LOAD ----
    print("\n" + "=" * 70)
    print("LOADING DATA")
    print("=" * 70)

    sales_raw = load_sales(DATA_DIR / "POC_AI_SALES_ANALYSIS.csv")
    print(f"  Sales loaded           : {len(sales_raw):,} rows")

    recv_path = DATA_DIR / "POC_AI_RECEIVING_ANALYSIS.csv"
    recv = load_receiving(recv_path) if recv_path.exists() else None
    if recv is not None:
        print(f"  Receiving table loaded : {len(recv):,} rows")
    else:
        print("  WARNING: Receiving table not found -- Signal D will be skipped")

    sku_master = load_sku_master(DATA_DIR / "POC_AI_SKUERP_MASTER.csv")
    print(f"  SKU master loaded      : {len(sku_master):,} rows\n")

    # ---- VALIDATE ----
    validate_data(sales_raw)

    # ---- AGGREGATE ----
    print("Aggregating to daily SKU-store level ...")
    daily = aggregate_daily(sales_raw)
    print(f"  Daily aggregated rows  : {len(daily):,}")
    del sales_raw; gc.collect()

    # ---- PROCESS STORE-BY-STORE (write to CSV incrementally) ----
    stores = sorted(daily["store_id"].unique())
    n_stores = len(stores)
    print(f"\nProcessing {n_stores} stores (chunked to control memory) ...\n")

    csv_path = OUTPUT_DIR / "sales_with_stockout_flags.csv"
    first_write = True

    # Streaming accumulators
    class_counts = Counter()
    sku_so = Counter()
    pair_so = Counter()
    monthly_so = Counter()
    brand_stats = defaultdict(lambda: {"n": 0, "sum_orig": 0.0, "sum_imp": 0.0})
    cat_stats = defaultdict(lambda: {"n": 0, "sum_orig": 0.0, "sum_imp": 0.0})
    store_month_stats = defaultdict(lambda: {"total": 0, "so": 0})
    sku_agg = defaultdict(lambda: {"days": 0, "so": 0, "sum_imp": 0.0})
    store_agg = defaultdict(lambda: {"days": 0, "so": 0, "sum_imp": 0.0})
    total_rows = 0
    total_so = 0
    total_imp = 0
    sum_units = 0.0
    sum_imp_demand = 0.0

    for i, sid in enumerate(stores, 1):
        store_daily = daily[daily["store_id"] == sid]
        result = process_store(sid, store_daily, recv, sku_master)
        if len(result) > 0:
            # Write to CSV
            result.to_csv(csv_path, mode="a" if not first_write else "w",
                          header=first_write, index=False)
            first_write = False

            # --- Accumulate stats ---
            n = len(result)
            total_rows += n

            # Classification
            for cls, cnt in result["zero_sales_type"].value_counts().items():
                class_counts[cls] += cnt

            # Stockout flags
            so_mask = result["stockout_flag"] == 1
            so_count = int(so_mask.sum())
            total_so += so_count
            total_imp += int(result["is_imputed"].sum())
            sum_units += float(result["units_sold"].sum())
            sum_imp_demand += float(result["demand_imputed"].sum())

            # Per-SKU and per-pair stockout counts
            if so_count > 0:
                so_rows = result.loc[so_mask]
                for sku, cnt in so_rows.groupby("sku_id").size().items():
                    sku_so[sku] += cnt
                for (_, sku), cnt in so_rows.groupby(["store_id", "sku_id"]).size().items():
                    pair_so[(sid, sku)] += cnt
                # Monthly
                ym_so = so_rows["date"].dt.to_period("M").astype(str)
                for m, cnt in ym_so.value_counts().items():
                    monthly_so[m] += cnt

            # Brand / category stats
            for col, sdict in [("brand", brand_stats), ("sport_category", cat_stats)]:
                if col in result.columns:
                    mask = result[col].notna()
                    if mask.any():
                        for val, grp in result.loc[mask].groupby(col):
                            sdict[val]["n"] += len(grp)
                            sdict[val]["sum_orig"] += float(grp["units_sold"].sum())
                            sdict[val]["sum_imp"] += float(grp["demand_imputed"].sum())

            # Store-month stats (for heatmap)
            ym_all = result["date"].dt.to_period("M").astype(str)
            for m in ym_all.unique():
                m_mask = ym_all == m
                store_month_stats[(sid, m)]["total"] += int(m_mask.sum())
                store_month_stats[(sid, m)]["so"] += int(result.loc[m_mask, "stockout_flag"].sum())

            # SKU-level agg (for Excel)
            for sku, grp in result.groupby("sku_id"):
                sku_agg[sku]["days"] += len(grp)
                sku_agg[sku]["so"] += int(grp["stockout_flag"].sum())
                sku_agg[sku]["sum_imp"] += float(grp["demand_imputed"].sum())

            # Store-level agg (for Excel)
            store_agg[sid]["days"] += n
            store_agg[sid]["so"] += so_count
            store_agg[sid]["sum_imp"] += float(result["demand_imputed"].sum())

            del result; gc.collect()

        if i % 50 == 0 or i == n_stores:
            print(f"  [{i:>3d}/{n_stores}] stores processed")

    del daily, recv, sku_master; gc.collect()

    print(f"\n  Results written to CSV: {total_rows:,} rows\n")

    # Build aggregation dict for downstream functions
    agg = {
        "total_rows": total_rows,
        "total_so": total_so,
        "total_imp": total_imp,
        "sum_units": sum_units,
        "sum_imp_demand": sum_imp_demand,
        "class_counts": dict(class_counts),
        "sku_so": dict(sku_so),
        "pair_so": dict(pair_so),
        "monthly_so": dict(monthly_so),
        "brand_stats": dict(brand_stats),
        "cat_stats": dict(cat_stats),
        "store_month_stats": dict(store_month_stats),
        "sku_agg": dict(sku_agg),
        "store_agg": dict(store_agg),
    }

    # ---- SUMMARY ----
    print_summary_stats(agg)

    # ---- PLOTS ----
    plot_eda(agg)

    # ---- EXPORT ----
    export_results(agg)

    # ---- FINAL SUMMARY ----
    print_final_summary(agg)


if __name__ == "__main__":
    main()
