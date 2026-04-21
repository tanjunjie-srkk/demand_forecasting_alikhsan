"""Feature engineering for weekly Category-level demand forecasting.

Produces the validated 17-feature set (Tier 1+2) from Stage 2 study:
  - Lags: lag_1, lag_2, lag_4, lag_8, lag_13
  - Rolling: rolling_mean_4w, rolling_mean_8w, rolling_std_4w, rolling_std_8w
  - Derived: demand_slope_8w, pct_change_1w, cumulative_sales, weeks_since_first_sale
  - Calendar: month, sin_week
  - Holiday: is_ramadan, is_cny

When ``include_external_calendar=True``, expands to 22 features (Stage 2b):
  - Holiday (upgraded): ramadan_week_num (replaces is_ramadan), is_cny
  - External Calendar (5): is_national_sale, is_northeast_monsoon, is_epl_season,
    is_school_holiday, is_school_reopen_pre2w

All rolling/derived features use .shift(1) to prevent forward leakage.
All external calendar features are deterministic and known ≥26 weeks ahead.
"""

from __future__ import annotations

from typing import Any

from mlflow import config
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Holiday detection
# ---------------------------------------------------------------------------

def _add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add is_ramadan and is_cny weekly flags using the ``holidays`` library."""
    try:
        import holidays as hd
    except ImportError:
        df["is_ramadan"] = 0
        df["is_cny"] = 0
        return df

    years = sorted(df["Week Start"].dt.year.unique())
    years_range = range(min(years), max(years) + 2)
    my_hols = hd.Malaysia(years=years_range)

    # Collect first occurrence per year (Raya and CNY span 2 public-holiday days)
    raya_by_year: dict[int, pd.Timestamp] = {}
    cny_by_year: dict[int, pd.Timestamp] = {}

    for dt, name in sorted(my_hols.items()):
        nl = name.lower()
        if any(k in nl for k in ("raya", "ramadan", "puasa", "aidilfitri", "eid al-fitr")):
            ts = pd.Timestamp(dt)
            if ts.year not in raya_by_year or ts < raya_by_year[ts.year]:
                raya_by_year[ts.year] = ts
        elif any(k in nl for k in ("chinese", "cny", "tahun baru cina", "tahun baharu cina", "lunar")) and "islamic" not in nl:
            ts = pd.Timestamp(dt)
            if ts.year not in cny_by_year or ts < cny_by_year[ts.year]:
                cny_by_year[ts.year] = ts

    def _to_monday(d: pd.Timestamp) -> pd.Timestamp:
        return (d - pd.Timedelta(days=d.weekday())).normalize()

    # Ramadan ≈ 4 weeks before Hari Raya Aidilfitri
    ramadan_weeks: set[pd.Timestamp] = set()
    for raya_date in raya_by_year.values():
        for w in range(1, 5):
            ramadan_weeks.add(_to_monday(raya_date - pd.Timedelta(weeks=w)))

    # CNY week
    cny_weeks: set[pd.Timestamp] = set()
    for cny_date in cny_by_year.values():
        cny_weeks.add(_to_monday(cny_date))

    week_starts = df["Week Start"].dt.normalize()
    df["is_ramadan"] = week_starts.isin(ramadan_weeks).astype(int)
    df["is_cny"] = week_starts.isin(cny_weeks).astype(int)
    return df


# ---------------------------------------------------------------------------
# External calendar features (Stage 2b validated)
# ---------------------------------------------------------------------------

def _add_external_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 6 validated external calendar features from Stage 2b.

    All features are deterministic, calendar-based, and known ≥26 weeks ahead.
    No target variable dependency.  No leakage risk.

    Features added:
        ramadan_week_num      : ordinal 0–4 (replaces binary is_ramadan)
        is_national_sale      : Malaysian national sale campaigns
        is_northeast_monsoon  : Nov–Mar wet season
        is_epl_season         : EPL football season window
        is_school_holiday     : Malaysian school holiday periods
        is_school_reopen_pre2w: 2 weeks before school reopens
    """
    try:
        import holidays as hd
    except ImportError:
        for col in [
            "ramadan_week_num", "is_national_sale", "is_northeast_monsoon",
            "is_epl_season", "is_school_holiday", "is_school_reopen_pre2w",
        ]:
            df[col] = 0
        return df

    week_starts = df["Week Start"].dt.normalize()

    # ── Helper: resolve Raya dates via holidays library ─────────────────
    years = sorted(df["Week Start"].dt.year.unique())
    years_range = range(min(years), max(years) + 2)
    my_hols = hd.Malaysia(years=years_range)

    raya_by_year: dict[int, pd.Timestamp] = {}
    for dt, name in sorted(my_hols.items()):
        nl = name.lower()
        if any(k in nl for k in ("raya", "ramadan", "puasa", "aidilfitri", "eid al-fitr")):
            ts = pd.Timestamp(dt)
            if ts.year not in raya_by_year or ts < raya_by_year[ts.year]:
                raya_by_year[ts.year] = ts

    def _to_monday(d: pd.Timestamp) -> pd.Timestamp:
        return (d - pd.Timedelta(days=d.weekday())).normalize()

    # ── 1. ramadan_week_num (ordinal 0–4) ──────────────────────────────
    #   Week 1 = 4 weeks before Raya, Week 4 = 1 week before Raya
    ramadan_week_map: dict[pd.Timestamp, int] = {}
    for raya_date in raya_by_year.values():
        for w in range(1, 5):
            monday = _to_monday(raya_date - pd.Timedelta(weeks=w))
            week_num = 5 - w  # w=4→1, w=3→2, w=2→3, w=1→4
            ramadan_week_map[monday] = week_num

    df["ramadan_week_num"] = week_starts.map(ramadan_week_map).fillna(0).astype(int)

    # ── 2. is_national_sale ────────────────────────────────────────────
    #   Mega Sale: 15 Jun – 31 Jul (all years)
    #   Year-End Sale: 15 Nov – 31 Dec (all years)
    #   Super Sale: 1 Mar – 31 Mar (2025 onward only)
    def _in_national_sale(d: pd.Timestamp) -> int:
        m, day, yr = d.month, d.day, d.year
        if m == 6 and day >= 15:
            return 1
        if m == 7:
            return 1
        if m == 11 and day >= 15:
            return 1
        if m == 12:
            return 1
        if yr >= 2025 and m == 3:
            return 1
        return 0

    df["is_national_sale"] = week_starts.map(_in_national_sale).astype(int)

    # ── 3. is_northeast_monsoon (Nov–Mar) ──────────────────────────────
    df["is_northeast_monsoon"] = week_starts.dt.month.isin({11, 12, 1, 2, 3}).astype(int)

    # ── 4. is_epl_season ───────────────────────────────────────────────
    epl_seasons = [
        (pd.Timestamp("2022-08-05"), pd.Timestamp("2023-05-28")),
        (pd.Timestamp("2023-08-11"), pd.Timestamp("2024-05-19")),
        (pd.Timestamp("2024-08-16"), pd.Timestamp("2025-05-25")),
        (pd.Timestamp("2025-08-16"), pd.Timestamp("2026-05-24")),
        (pd.Timestamp("2026-08-14"), pd.Timestamp("2027-05-23")),
    ]

    def _in_epl(d: pd.Timestamp) -> int:
        for start, end in epl_seasons:
            if start <= d <= end:
                return 1
        return 0

    df["is_epl_season"] = week_starts.map(_in_epl).astype(int)

    # ── 5. is_school_holiday (approximate Group B weeks) ───────────────
    #   Mid-term 1: week 22–23, Mid-year: week 26–27,
    #   Mid-term 2: week 36–37, Year-end: week 47–52 + week 1–5
    school_hol_weeks = {1, 2, 3, 4, 5, 22, 23, 26, 27, 36, 37, 47, 48, 49, 50, 51, 52}

    iso_week = week_starts.dt.isocalendar().week.astype(int)
    df["is_school_holiday"] = iso_week.isin(school_hol_weeks).astype(int)

    # ── 6. is_school_reopen_pre2w (2 weeks before each reopen) ─────────
    #   Reopen after mid-term 1: ~week 24 → flag weeks 22, 23
    #   Reopen after mid-year:   ~week 28 → flag weeks 26, 27
    #   Reopen after mid-term 2: ~week 38 → flag weeks 36, 37
    #   Reopen after year-end:   ~week 6–7 → flag weeks 4, 5
    reopen_pre2w_weeks = {4, 5, 22, 23, 26, 27, 36, 37}
    df["is_school_reopen_pre2w"] = iso_week.isin(reopen_pre2w_weeks).astype(int)

    return df


# ---------------------------------------------------------------------------
# Pricing & Discount Features (from Gross Amount vs Sales Amount)
# ---------------------------------------------------------------------------

def _add_pricing_features(
    df: pd.DataFrame,
    group_col: str | list[str],
    target_col: str = "Sales Qty",
) -> pd.DataFrame:
    """Add pricing features derived from Sales Amount and Gross Amount.

    Features added:
        avg_price_per_unit : Sales Amount / Sales Qty (forward-filled within group)
        discount_rate      : (Gross Amount - Sales Amount) / Gross Amount
        discount_flag      : Binary indicator: discount_rate > 5%
        price_change_wow   : Week-over-week % change in avg_price_per_unit (shifted)
        promo_start_flag   : Transition from non-promo to promo week
        promo_end_flag     : Transition from promo to non-promo week
    """
    _group = group_col if isinstance(group_col, list) else [group_col]

    # ── avg_price_per_unit ─────────────────────────────────────────────
    if "Sales Amount" in df.columns:
        df["avg_price_per_unit"] = np.where(
            df[target_col] > 0,
            df["Sales Amount"] / df[target_col],
            np.nan,
        )
        df["avg_price_per_unit"] = df.groupby(_group)["avg_price_per_unit"].transform(
            lambda x: x.ffill()
        )
        group_median_price = df.groupby(_group)["avg_price_per_unit"].transform("median")
        df["avg_price_per_unit"] = df["avg_price_per_unit"].fillna(group_median_price).fillna(0)
    else:
        df["avg_price_per_unit"] = 0

    # ── discount_rate ──────────────────────────────────────────────────
    if "Gross Amount" in df.columns and "Sales Amount" in df.columns:
        df["discount_rate"] = np.where(
            df["Gross Amount"] > 0,
            (df["Gross Amount"] - df["Sales Amount"]) / df["Gross Amount"],
            0,
        )
        df["discount_rate"] = df["discount_rate"].clip(0, 1)
    else:
        import warnings as _w
        _w.warn("Gross Amount not found — discount_rate will be all zeros")
        df["discount_rate"] = 0

    # ── discount_flag ──────────────────────────────────────────────────
    df["discount_flag"] = (df["discount_rate"] > 0.05).astype(int)

    # ── price_change_wow (shifted — safe) ──────────────────────────────
    df["price_change_wow"] = (
        df.groupby(_group)["avg_price_per_unit"]
        .transform(lambda x: x.pct_change().shift(1))
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
        .clip(-5, 5)
    )

    # ── promo_start_flag & promo_end_flag ──────────────────────────────
    df["_discount_flag_lag1"] = df.groupby(_group)["discount_flag"].shift(1).fillna(0)
    df["promo_start_flag"] = (
        (df["discount_flag"] == 1) & (df["_discount_flag_lag1"] == 0)
    ).astype(int)
    df["promo_end_flag"] = (
        (df["discount_flag"] == 0) & (df["_discount_flag_lag1"] == 1)
    ).astype(int)
    df.drop(columns=["_discount_flag_lag1"], inplace=True, errors="ignore")

    return df


# ---------------------------------------------------------------------------
# Core pipeline functions
# ---------------------------------------------------------------------------

def filter_forecastable_skus(
    weekly_sku_ts: pd.DataFrame,
    min_weeks: int,
    group_col: list[str] = [""],
) -> tuple[pd.DataFrame, list]:

    week_counts = (
        weekly_sku_ts.groupby(group_col)["Week Start"]
        .nunique()
        .reset_index(name="_week_count")
    )

    forecastable_df = week_counts[week_counts["_week_count"] >= min_weeks].drop(columns="_week_count")
    
    # Always returns list of tuples regardless of group_col length
    forecastable = list(forecastable_df.itertuples(index=False, name=None))

    filtered = weekly_sku_ts.merge(forecastable_df, on=group_col, how="inner").copy()

    return filtered, forecastable




def engineer_features(
    ts: pd.DataFrame,
    lag_features: list[int],
    rolling_windows: list[int],
    include_time_features: bool = True,
    include_holidays: bool = True,
    include_external_calendar: bool = False,
    include_pricing_features: bool = False,
    group_col: str = "Category",
    target_col: str = "Sales Qty",
) -> pd.DataFrame:
    """Engineer the validated Tier 1+2 feature set for category-level forecasting.

    All demand-derived features use ``shift(1)`` or explicit lags to guarantee
    no forward leakage.  The function is idempotent — calling it twice on the
    same dataframe produces identical results.
    """
    df = ts.copy()
    df["Week Start"] = pd.to_datetime(df["Week Start"])
    sort_cols = (group_col if isinstance(group_col, list) else [group_col]) + ["Week Start"]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    grouped_target = df.groupby(group_col)[target_col]
    # Series.groupby() needs a list of 1-D arrays when group_col has multiple columns
    _group_keys = [df[c] for c in (group_col if isinstance(group_col, list) else [group_col])]

    # ── 1. Lag features (inherently safe — past data) ──────────────────────
    for lag in lag_features:
        df[f"lag_{lag}"] = grouped_target.shift(lag)

    # ── 2. Rolling statistics (shifted by 1 to exclude current week) ───────
    shifted = grouped_target.shift(1)
    for window in rolling_windows:
        min_p = max(2, window // 2)
        df[f"rolling_mean_{window}w"] = (
            shifted
            .groupby(_group_keys)
            .transform(lambda s, w=window, mp=min_p: s.rolling(w, min_periods=mp).mean())
        )
        df[f"rolling_std_{window}w"] = (
            shifted
            .groupby(_group_keys)
            .transform(lambda s, w=window, mp=min_p: s.rolling(w, min_periods=mp).std())
        )

    # ── 3. Derived — pct_change_1w (from lag_1 & lag_2, leak-safe) ────────
    df["pct_change_1w"] = (
        (df["lag_1"] - df["lag_2"]) / df["lag_2"].replace(0, np.nan)
    ).fillna(0).clip(-5, 5)

    # ── 4. Derived — demand_slope_8w (linear slope of shifted 8-week window)
    _x8 = np.arange(8, dtype=float)
    _x8_mean = _x8.mean()
    _ss_xx8 = float(((_x8 - _x8_mean) ** 2).sum())  # = 42.0

    def _slope8(y: np.ndarray) -> float:
        return float(np.sum((_x8 - _x8_mean) * (y - y.mean())) / _ss_xx8)

    df["demand_slope_8w"] = (
        shifted
        .groupby(_group_keys)
        .transform(lambda s: s.rolling(8, min_periods=8).apply(_slope8, raw=True))
    )

    # ── 5. Cumulative — cumulative_sales (shifted running total) ──────────
    df["cumulative_sales"] = (
        grouped_target.shift(1)
        .groupby(_group_keys)
        .cumsum()
    )

    # ── 6. Cumulative — weeks_since_first_sale ────────────────────────────
    first_sale = df.groupby(group_col)["Week Start"].transform("min")
    df["weeks_since_first_sale"] = ((df["Week Start"] - first_sale).dt.days / 7).astype(int)

    # ── 7. Calendar features ──────────────────────────────────────────────
    if include_time_features:
        df["month"] = df["Week Start"].dt.month
        week_num = df["Week Start"].dt.isocalendar().week.astype(int)
        df["sin_week"] = np.sin(2 * np.pi * week_num / 52)
        df["cos_week"] = np.cos(2 * np.pi * week_num / 52)

    # ── 8. Holiday features ───────────────────────────────────────────────
    if include_holidays:
        df = _add_holiday_features(df)

    # ── 9. External calendar features (Stage 2b validated) ────────────────
    if include_external_calendar:
        df = _add_external_calendar_features(df)
        # ramadan_week_num supersedes is_ramadan (strictly more information)
        if "is_ramadan" in df.columns and "ramadan_week_num" in df.columns:
            df = df.drop(columns=["is_ramadan"])

    # ── 10. Pricing features (Stage 2 Outlet×Category validated) ──────────
    if include_pricing_features:
        df = _add_pricing_features(df, group_col=group_col, target_col=target_col)

    # ── Drop rows with insufficient lag history ───────────────────────────
    lag_cols = [f"lag_{lag}" for lag in lag_features]
    df = df.dropna(subset=lag_cols).reset_index(drop=True)

    return df


def build_feature_list(feature_config: dict[str, Any]) -> list[str]:
    """Build the ordered feature-name list matching ``engineer_features`` output.

    The default list corresponds to the validated Tier 1+2 set (17 features).
    """
    features: list[str] = []

    # Lag features
    for lag in feature_config["lag_features"]:
        features.append(f"lag_{lag}")

    # Rolling features
    for window in feature_config["rolling_windows"]:
        features.append(f"rolling_mean_{window}w")
        features.append(f"rolling_std_{window}w")

    # Derived features
    features.extend(["demand_slope_8w", "pct_change_1w"])
    features.extend(["cumulative_sales", "weeks_since_first_sale"])

    # Calendar features
    if feature_config.get("include_time_features", True):
        features.extend(["month", "sin_week"])

    # Holiday features
    if feature_config.get("include_holidays", True):
        if feature_config.get("include_external_calendar", False):
            features.append("ramadan_week_num")
        else:
            features.append("is_ramadan")
        features.append("is_cny")

    # External calendar features (Stage 2b)
    if feature_config.get("include_external_calendar", False):
        features.extend([
            "is_national_sale",
            "is_northeast_monsoon",
            "is_epl_season",
            "is_school_holiday",
            "is_school_reopen_pre2w",
        ])

    # Pricing features (Stage 2 Outlet×Category validated)
    if feature_config.get("include_pricing_features", False):
        features.extend([
            "avg_price_per_unit",
            "discount_rate",
            "price_change_wow",
            "promo_start_flag",
            "promo_end_flag",
        ])

    # Optional feature-level disable switch from config.
    # Example:
    # excluded_features: ["cumulative_sales", "weeks_since_first_sale"]
    excluded = set(feature_config.get("excluded_features", []) or [])
    if excluded:
        features = [f for f in features if f not in excluded]

    return features


def split_train_test(
    ts: pd.DataFrame,
    features: list[str],
    target: str,
    test_weeks: int,
) -> dict[str, Any]:
    """Simple temporal holdout split (legacy convenience wrapper).

    For production use, prefer ``src.data.splitter.walk_forward_split``
    which provides walk-forward CV with embargo gaps.
    """
    cutoff_date = ts["Week Start"].max() - pd.Timedelta(weeks=test_weeks)
    train = ts[ts["Week Start"] <= cutoff_date].copy()
    test = ts[ts["Week Start"] > cutoff_date].copy()

    return {
        "cutoff_date": cutoff_date,
        "train": train,
        "test": test,
        "X_train": train[features],
        "y_train": train[target],
        "X_test": test[features],
        "y_test": test[target],
    }
