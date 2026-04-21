"""
Build External Calendar Features Dataset
==========================================
Generates deterministic, calendar-based external features at weekly (ISO week)
granularity for the Al-Ikhsan demand forecasting pipeline.

Output: dataset/external/external_calendar_features.csv
Date range: 2023-01-02 to 2026-12-28 (~208 ISO weeks)

Feature families:
  1. Religious Festivals — Proximity Windows (Raya, CNY, Deepavali)
  2. Ramadan Period
  3. School Calendar (Malaysia MOE Kumpulan B)
  4. National Sale Campaigns & E-commerce Events
  5. Payday & Long Weekends
  6. Weather Seasonality & Sports Season (EPL)

All features are exogenous, deterministic, and known ≥26 weeks in advance.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "external"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "external_calendar_features.csv"


# ═══════════════════════════════════════════════════════════════════════════════
# 0. Helper: ISO-week scaffold
# ═══════════════════════════════════════════════════════════════════════════════
def _build_week_scaffold(start: str = "2023-01-02", end: str = "2026-12-28") -> pd.DataFrame:
    """One row per Monday-start ISO week."""
    weeks = pd.date_range(start=start, end=end, freq="W-MON")
    df = pd.DataFrame({"week_start": weeks})
    df["week_end"] = df["week_start"] + timedelta(days=6)
    return df


def _week_of(d: date) -> pd.Timestamp:
    """Return the Monday of the ISO week containing date *d*."""
    d = pd.Timestamp(d)
    return d - timedelta(days=d.weekday())


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Religious Festivals — Proximity Windows
# ═══════════════════════════════════════════════════════════════════════════════

# Hardcoded dates (to be cross-validated against `holidays` library)
HARDCODED_FESTIVALS = {
    "raya": {
        2023: date(2023, 4, 22),
        2024: date(2024, 4, 10),
        2025: date(2025, 3, 31),
        2026: date(2026, 3, 20),
    },
    "cny": {
        2023: date(2023, 1, 22),
        2024: date(2024, 2, 10),
        2025: date(2025, 1, 29),
        2026: date(2026, 2, 17),
    },
    "deepavali": {
        2023: date(2023, 11, 12),
        2024: date(2024, 11, 1),
        2025: date(2025, 10, 20),
        2026: date(2026, 11, 8),
    },
}

# Mapping from holidays library names to our festival keys
HOLIDAY_NAME_MAP = {
    "raya": ["Hari Raya Puasa", "Hari Raya Aidilfitri"],
    "cny": ["Chinese New Year", "Chinese New Year's Day"],
    "deepavali": ["Deepavali", "Diwali"],
}


def _validate_festival_dates() -> dict[str, dict[int, date]]:
    """
    Cross-validate hardcoded dates against `holidays.Malaysia()`.
    Returns the validated dates (library date preferred on mismatch).
    """
    print("=" * 80)
    print("VALIDATION REPORT: Religious Festival Dates")
    print("=" * 80)

    my_holidays = holidays.Malaysia(years=range(2023, 2027))
    validated = {}

    for festival, years in HARDCODED_FESTIVALS.items():
        validated[festival] = {}
        print(f"\n  {festival.upper()}")
        print(f"  {'Year':<6} {'Hardcoded':<14} {'Library':<14} {'Status'}")
        print(f"  {'-'*6} {'-'*14} {'-'*14} {'-'*10}")

        # Find library dates by scanning holiday names
        lib_dates: dict[int, date | None] = {y: None for y in years}
        for hol_date, hol_name in sorted(my_holidays.items()):
            for name_pattern in HOLIDAY_NAME_MAP[festival]:
                if name_pattern.lower() in hol_name.lower() and hol_date.year in lib_dates:
                    if lib_dates[hol_date.year] is None:
                        lib_dates[hol_date.year] = hol_date

        for yr, hc_date in sorted(years.items()):
            lb_date = lib_dates.get(yr)
            lb_str = str(lb_date) if lb_date else "NOT FOUND"
            if lb_date and lb_date == hc_date:
                status = "✓ MATCH"
                validated[festival][yr] = hc_date
            elif lb_date:
                status = "⚠ MISMATCH → using library"
                validated[festival][yr] = lb_date
            else:
                status = "⚠ LIB N/A → using hardcoded"
                validated[festival][yr] = hc_date
            print(f"  {yr:<6} {str(hc_date):<14} {lb_str:<14} {status}")

    print()
    return validated


def _build_festival_features(df: pd.DataFrame, validated: dict) -> pd.DataFrame:
    """
    For each festival, create proximity window flags and countdown.
    """
    for festival, years in validated.items():
        event_dates = sorted(years.values())
        event_weeks = [_week_of(d) for d in event_dates]

        pre_4w = np.zeros(len(df), dtype=np.int8)
        pre_2w = np.zeros(len(df), dtype=np.int8)
        week_flag = np.zeros(len(df), dtype=np.int8)
        post_2w = np.zeros(len(df), dtype=np.int8)
        countdown = np.full(len(df), -1, dtype=np.int16)

        for idx, row in df.iterrows():
            ws = row["week_start"]

            # Find next event
            next_event = None
            for ew in event_weeks:
                if ew >= ws:
                    next_event = ew
                    break

            if next_event is not None:
                weeks_until = int((next_event - ws).days / 7)

                # Countdown (capped at 12)
                countdown[idx] = min(weeks_until, 12)

                # Proximity windows
                if weeks_until == 0:
                    week_flag[idx] = 1
                elif 1 <= weeks_until <= 2:
                    pre_2w[idx] = 1
                elif 3 <= weeks_until <= 4:
                    pre_4w[idx] = 1

            # Post-event window: check previous events
            for ew in reversed(event_weeks):
                if ew <= ws:
                    weeks_after = int((ws - ew).days / 7)
                    if 1 <= weeks_after <= 2:
                        post_2w[idx] = 1
                    break

        df[f"{festival}_pre_4w"] = pre_4w
        df[f"{festival}_pre_2w"] = pre_2w
        df[f"{festival}_week"] = week_flag
        df[f"{festival}_post_2w"] = post_2w
        df[f"{festival}_countdown"] = countdown

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Ramadan Period
# ═══════════════════════════════════════════════════════════════════════════════

RAMADAN_START_DATES = {
    2023: date(2023, 3, 23),
    2024: date(2024, 3, 12),
    2025: date(2025, 3, 1),
    2026: date(2026, 2, 18),
}

RAMADAN_DURATION_DAYS = 30


def _validate_ramadan_dates(validated_raya: dict[int, date]) -> dict[int, date]:
    """Cross-check Ramadan start ≈ Raya - 30 days."""
    print("=" * 80)
    print("VALIDATION REPORT: Ramadan Start Dates")
    print("=" * 80)
    print(f"\n  {'Year':<6} {'Hardcoded':<14} {'Raya-30d':<14} {'Diff (days)':<12} {'Status'}")
    print(f"  {'-'*6} {'-'*14} {'-'*14} {'-'*12} {'-'*10}")

    validated = {}
    for yr, ram_start in sorted(RAMADAN_START_DATES.items()):
        raya_date = validated_raya.get(yr)
        if raya_date:
            implied_start = raya_date - timedelta(days=30)
            diff = abs((ram_start - implied_start).days)
            status = "✓ OK" if diff <= 3 else "⚠ CHECK"
            print(f"  {yr:<6} {str(ram_start):<14} {str(implied_start):<14} {diff:<12} {status}")
        else:
            print(f"  {yr:<6} {str(ram_start):<14} {'N/A':<14} {'N/A':<12} {'N/A'}")
        validated[yr] = ram_start

    # Cross-check with Nuzul Al-Quran (mid-Ramadan, ~day 17)
    my_holidays = holidays.Malaysia(years=range(2023, 2027))
    print("\n  Nuzul Al-Quran cross-check (should fall mid-Ramadan, ~day 17):")
    for hol_date, hol_name in sorted(my_holidays.items()):
        if "nuzul" in hol_name.lower():
            yr = hol_date.year
            if yr in validated:
                day_in_ramadan = (hol_date - validated[yr]).days
                print(f"    {yr}: Nuzul Al-Quran = {hol_date} → day {day_in_ramadan} of Ramadan")

    print()
    return validated


def _build_ramadan_features(df: pd.DataFrame, ramadan_starts: dict[int, date]) -> pd.DataFrame:
    is_ramadan = np.zeros(len(df), dtype=np.int8)
    ramadan_week_num = np.zeros(len(df), dtype=np.int8)
    is_pre_ramadan = np.zeros(len(df), dtype=np.int8)

    for idx, row in df.iterrows():
        ws = row["week_start"]
        we = row["week_end"]

        for yr, ram_start in ramadan_starts.items():
            ram_end = ram_start + timedelta(days=RAMADAN_DURATION_DAYS - 1)
            pre_ram_start = ram_start - timedelta(days=7)

            # Check overlap with Ramadan
            if ws.date() <= ram_end and we.date() >= ram_start:
                is_ramadan[idx] = 1
                # Week number within Ramadan
                days_since_start = max(0, (ws.date() - ram_start).days)
                wk = min(days_since_start // 7 + 1, 4)
                ramadan_week_num[idx] = wk

            # Pre-Ramadan week
            if ws.date() <= ram_start and we.date() >= pre_ram_start:
                if is_ramadan[idx] == 0:  # Don't flag if already in Ramadan
                    is_pre_ramadan[idx] = 1

    df["is_ramadan"] = is_ramadan
    df["ramadan_week_num"] = ramadan_week_num
    df["is_pre_ramadan"] = is_pre_ramadan
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 3. School Calendar (Malaysia MOE Kumpulan B — Selangor/KL group)
# ═══════════════════════════════════════════════════════════════════════════════

# Source: MOE published calendars, cutisekolah.com.my, kalendarmalaysia.com
# Kumpulan B = Selangor, KL, Putrajaya, Johor, Melaka, Negeri Sembilan, Pahang,
#              Perak, Perlis, Penang, Sabah, Sarawak
# Dates are approximate (±1 week) based on published calendars.
SCHOOL_HOLIDAYS_KUMPULAN_B = {
    2023: [
        # Term 1 break
        (date(2023, 3, 18), date(2023, 3, 26), "term1_break"),
        # Mid-year break
        (date(2023, 5, 27), date(2023, 6, 11), "midyear_break"),
        # Term 3 break
        (date(2023, 8, 19), date(2023, 8, 27), "term3_break"),
        # Year-end break
        (date(2023, 11, 25), date(2023, 12, 31), "yearend_break"),
    ],
    2024: [
        (date(2024, 3, 16), date(2024, 3, 24), "term1_break"),
        (date(2024, 5, 25), date(2024, 6, 9), "midyear_break"),
        (date(2024, 8, 17), date(2024, 8, 25), "term3_break"),
        (date(2024, 11, 23), date(2024, 12, 31), "yearend_break"),
    ],
    2025: [
        (date(2025, 3, 15), date(2025, 3, 23), "term1_break"),
        (date(2025, 5, 24), date(2025, 6, 8), "midyear_break"),
        (date(2025, 8, 16), date(2025, 8, 24), "term3_break"),
        (date(2025, 11, 22), date(2025, 12, 31), "yearend_break"),
    ],
    2026: [
        (date(2026, 3, 14), date(2026, 3, 22), "term1_break"),
        (date(2026, 5, 23), date(2026, 6, 7), "midyear_break"),
        (date(2026, 8, 15), date(2026, 8, 23), "term3_break"),
        (date(2026, 11, 21), date(2026, 12, 28), "yearend_break"),
    ],
}

# School reopen dates (first day after each break)
SCHOOL_REOPEN_DATES: list[date] = []
for yr, breaks in SCHOOL_HOLIDAYS_KUMPULAN_B.items():
    for _, end_d, _ in breaks:
        reopen = end_d + timedelta(days=1)
        SCHOOL_REOPEN_DATES.append(reopen)
# Also add term start dates
SCHOOL_REOPEN_DATES.extend([
    date(2023, 1, 3), date(2024, 1, 2), date(2025, 1, 2), date(2026, 1, 2),
])
SCHOOL_REOPEN_DATES.sort()


def _validate_school_calendar():
    print("=" * 80)
    print("VALIDATION REPORT: School Calendar (Kumpulan B)")
    print("=" * 80)
    print("\n  Sources: MOE published calendars, cutisekolah.com.my, kalendarmalaysia.com")
    for yr, breaks in sorted(SCHOOL_HOLIDAYS_KUMPULAN_B.items()):
        print(f"\n  {yr}:")
        for start, end, label in breaks:
            duration = (end - start).days + 1
            print(f"    {label:16s}: {start} to {end}  ({duration} days)")
    print()


def _build_school_features(df: pd.DataFrame) -> pd.DataFrame:
    is_school_holiday = np.zeros(len(df), dtype=np.int8)
    is_school_reopen_pre2w = np.zeros(len(df), dtype=np.int8)
    is_midyear_break = np.zeros(len(df), dtype=np.int8)
    is_yearend_break = np.zeros(len(df), dtype=np.int8)

    for idx, row in df.iterrows():
        ws = row["week_start"].date()
        we = row["week_end"].date()

        for yr, breaks in SCHOOL_HOLIDAYS_KUMPULAN_B.items():
            for start, end, label in breaks:
                # Does this week overlap the holiday?
                if ws <= end and we >= start:
                    is_school_holiday[idx] = 1
                    if label == "midyear_break":
                        is_midyear_break[idx] = 1
                    elif label == "yearend_break":
                        is_yearend_break[idx] = 1

        # Back-to-school: 1-2 weeks before a reopen date
        for reopen in SCHOOL_REOPEN_DATES:
            days_until_reopen = (reopen - ws).days
            if 0 <= days_until_reopen <= 14:  # Within 2 weeks
                is_school_reopen_pre2w[idx] = 1
                break

    df["is_school_holiday"] = is_school_holiday
    df["is_school_reopen_pre2w"] = is_school_reopen_pre2w
    df["is_midyear_break"] = is_midyear_break
    df["is_yearend_break"] = is_yearend_break
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 4. National Sale Campaigns & E-commerce Events
# ═══════════════════════════════════════════════════════════════════════════════

# Source: Tourism Malaysia, malaysia.travel, press releases
# Super Sale: 2025+ only (1-31 March)
# Mega Sale: 15 Jun - 31 Jul (all years)
# Year-End Sale: 15 Nov - 31 Dec (all years)
NATIONAL_SALES = []
for yr in range(2023, 2027):
    # Mega Sale (all years)
    NATIONAL_SALES.append((date(yr, 6, 15), date(yr, 7, 31), "mega_sale"))
    # Year-End Sale (all years)
    NATIONAL_SALES.append((date(yr, 11, 15), date(yr, 12, 31), "year_end_sale"))
    # Super Sale (2025+ only)
    if yr >= 2025:
        NATIONAL_SALES.append((date(yr, 3, 1), date(yr, 3, 31), "super_sale"))


def _validate_national_sales():
    print("=" * 80)
    print("VALIDATION REPORT: National Sale Campaigns")
    print("=" * 80)
    print("\n  Source: Tourism Malaysia (https://www.malaysia.travel), press releases")
    print("  Note: Super Sale introduced from 2025 onward.")
    for start, end, label in sorted(NATIONAL_SALES):
        print(f"    {start.year} {label:16s}: {start} to {end}")
    print()


def _build_national_sale_features(df: pd.DataFrame) -> pd.DataFrame:
    is_national_sale = np.zeros(len(df), dtype=np.int8)
    national_sale_type = ["none"] * len(df)
    is_1111_week = np.zeros(len(df), dtype=np.int8)
    is_1212_week = np.zeros(len(df), dtype=np.int8)

    for idx, row in df.iterrows():
        ws = row["week_start"].date()
        we = row["week_end"].date()

        for start, end, label in NATIONAL_SALES:
            if ws <= end and we >= start:
                is_national_sale[idx] = 1
                if national_sale_type[idx] == "none":
                    national_sale_type[idx] = label

        # E-commerce mega dates
        yr = ws.year
        nov11 = date(yr, 11, 11)
        dec12 = date(yr, 12, 12)
        if ws <= nov11 <= we:
            is_1111_week[idx] = 1
        if ws <= dec12 <= we:
            is_1212_week[idx] = 1

    df["is_national_sale"] = is_national_sale
    df["national_sale_type"] = national_sale_type
    df["is_1111_week"] = is_1111_week
    df["is_1212_week"] = is_1212_week
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Payday & Long Weekends
# ═══════════════════════════════════════════════════════════════════════════════

def _build_payday_longweekend_features(df: pd.DataFrame) -> pd.DataFrame:
    my_holidays_obj = holidays.Malaysia(years=range(2023, 2027))
    is_payday_week = np.zeros(len(df), dtype=np.int8)
    is_long_weekend = np.zeros(len(df), dtype=np.int8)

    for idx, row in df.iterrows():
        ws = row["week_start"].date()

        # Payday: week contains any day from 25th-31st of month
        for d in range(7):
            day = ws + timedelta(days=d)
            if day.day >= 25:
                is_payday_week[idx] = 1
                break

        # Long weekend: public holiday on Mon/Fri (3-day), or Tue/Thu (bridge day)
        for d in range(7):
            day = ws + timedelta(days=d)
            if day in my_holidays_obj:
                dow = day.weekday()  # 0=Mon, 4=Fri
                if dow in (0, 4):  # Monday or Friday → 3-day weekend
                    is_long_weekend[idx] = 1
                elif dow in (1, 3):  # Tuesday or Thursday → bridge day
                    is_long_weekend[idx] = 1

    df["is_payday_week"] = is_payday_week
    df["is_long_weekend"] = is_long_weekend

    print("=" * 80)
    print("VALIDATION REPORT: Payday & Long Weekends")
    print("=" * 80)
    print(f"\n  Payday weeks (contain 25th-31st): {is_payday_week.sum()} / {len(df)}")
    print(f"  Long weekend weeks: {is_long_weekend.sum()} / {len(df)}")
    print(f"  Holiday source: holidays.Malaysia(years=range(2023,2027))")
    print()

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Weather Seasonality & Sports Season (EPL)
# ═══════════════════════════════════════════════════════════════════════════════

# EPL season dates (confirmed from Wikipedia)
EPL_SEASONS = [
    (date(2023, 8, 11), date(2024, 5, 19)),   # 2023/24
    (date(2024, 8, 16), date(2025, 5, 25)),   # 2024/25 (16 Aug per Wikipedia infobox)
    (date(2025, 8, 15), date(2026, 5, 24)),   # 2025/26 (15 Aug per Wikipedia infobox)
]


def _validate_weather_sports():
    print("=" * 80)
    print("VALIDATION REPORT: Weather Seasonality & EPL Season")
    print("=" * 80)
    print("\n  Monsoon phases (deterministic, Malaysia Met Dept):")
    print("    Northeast monsoon : Nov–Mar (heavy rain)")
    print("    Inter-monsoon 1   : Apr–May")
    print("    Southwest monsoon : Jun–Sep")
    print("    Inter-monsoon 2   : Oct")
    print("\n  EPL Season Dates (confirmed from Wikipedia):")
    for start, end in EPL_SEASONS:
        print(f"    {start} to {end}")
    print()


def _build_weather_sports_features(df: pd.DataFrame) -> pd.DataFrame:
    monsoon_phase = []
    is_northeast_monsoon = np.zeros(len(df), dtype=np.int8)
    is_epl_season = np.zeros(len(df), dtype=np.int8)

    for idx, row in df.iterrows():
        ws = row["week_start"]
        month = ws.month

        # Monsoon phase
        if month in (11, 12, 1, 2, 3):
            monsoon_phase.append("northeast")
            is_northeast_monsoon[idx] = 1
        elif month in (4, 5):
            monsoon_phase.append("inter_monsoon_1")
        elif month in (6, 7, 8, 9):
            monsoon_phase.append("southwest")
        else:  # October
            monsoon_phase.append("inter_monsoon_2")

        # EPL season
        ws_date = ws.date()
        for epl_start, epl_end in EPL_SEASONS:
            if epl_start <= ws_date <= epl_end:
                is_epl_season[idx] = 1
                break

    df["monsoon_phase"] = monsoon_phase
    df["is_northeast_monsoon"] = is_northeast_monsoon
    df["is_epl_season"] = is_epl_season
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN: Assemble & Validate
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 80)
    print("  BUILDING EXTERNAL CALENDAR FEATURES")
    print("=" * 80 + "\n")

    # ── 0. Scaffold ──
    df = _build_week_scaffold()
    print(f"Week scaffold: {len(df)} weeks from {df['week_start'].min().date()} to {df['week_start'].max().date()}\n")

    # ── 1. Religious Festivals ──
    validated_festivals = _validate_festival_dates()
    df = _build_festival_features(df, validated_festivals)

    # ── 2. Ramadan ──
    ramadan_starts = _validate_ramadan_dates(validated_festivals["raya"])
    df = _build_ramadan_features(df, ramadan_starts)

    # ── 3. School Calendar ──
    _validate_school_calendar()
    df = _build_school_features(df)

    # ── 4. National Sales ──
    _validate_national_sales()
    df = _build_national_sale_features(df)

    # ── 5. Payday & Long Weekends ──
    df = _build_payday_longweekend_features(df)

    # ── 6. Weather & Sports ──
    _validate_weather_sports()
    df = _build_weather_sports_features(df)

    # ── Drop helper column ──
    df = df.drop(columns=["week_end"])

    # ══════════════════════════════════════════════════════════════════════════
    # COVERAGE STATS
    # ══════════════════════════════════════════════════════════════════════════
    print("=" * 80)
    print("FEATURE COVERAGE STATISTICS")
    print("=" * 80)
    feature_cols = [c for c in df.columns if c != "week_start"]
    for col in feature_cols:
        if df[col].dtype in ("int8", "int16", "int64", "float64"):
            nonzero = (df[col] != 0).sum()
            pct = nonzero / len(df) * 100
            print(f"  {col:30s}: {nonzero:4d} non-zero  ({pct:5.1f}%)")
        else:
            nunique = df[col].nunique()
            print(f"  {col:30s}: {nunique:4d} unique values (categorical)")

    # ══════════════════════════════════════════════════════════════════════════
    # ASSERTIONS
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'=' * 80}")
    print("FINAL ASSERTIONS")
    print("=" * 80)

    # No NaN
    nan_counts = df.isna().sum()
    total_nan = nan_counts.sum()
    assert total_nan == 0, f"Found {total_nan} NaN values!"
    print(f"  ✓ No NaN values (0 total)")

    # Date range
    min_date = df["week_start"].min().date()
    max_date = df["week_start"].max().date()
    assert min_date == date(2023, 1, 2), f"Start date mismatch: {min_date}"
    assert max_date == date(2026, 12, 28), f"End date mismatch: {max_date}"
    print(f"  ✓ Date range: {min_date} to {max_date}")

    # ~208 weeks
    n_weeks = len(df)
    assert 207 <= n_weeks <= 210, f"Unexpected week count: {n_weeks}"
    print(f"  ✓ Week count: {n_weeks}")

    # ══════════════════════════════════════════════════════════════════════════
    # SAVE
    # ══════════════════════════════════════════════════════════════════════════
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n  → Saved to {OUTPUT_PATH}")
    print(f"  → Shape: {df.shape}")
    print(f"  → Columns: {list(df.columns)}")
    print(f"\n✓ External calendar features build complete.\n")

    return df


if __name__ == "__main__":
    main()
