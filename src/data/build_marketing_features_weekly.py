from __future__ import annotations

import argparse
import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.worksheet.worksheet import Worksheet

MONTH_LOOKUP = {
    "JAN": 1,
    "JANUARY": 1,
    "FEB": 2,
    "FEBRUARY": 2,
    "MAR": 3,
    "MARCH": 3,
    "APR": 4,
    "APRIL": 4,
    "MAY": 5,
    "JUN": 6,
    "JUNE": 6,
    "JUL": 7,
    "JULY": 7,
    "AUG": 8,
    "AUGUST": 8,
    "SEP": 9,
    "SEPT": 9,
    "SEPTEMBER": 9,
    "OCT": 10,
    "OCTOBER": 10,
    "NOV": 11,
    "NOVEMBER": 11,
    "DEC": 12,
    "DECEMBER": 12,
}

BRANDS = [
    "adidas",
    "nike",
    "puma",
    "skechers",
    "under armour",
    "umbro",
    "teva",
    "diadora",
    "new balance",
]

CHANNEL_PATTERNS = {
    "channel_ais": ["AL-IKHSAN SPORTS", "AIS"],
    "channel_sw": ["SPORTS WAREHOUSE BY AL-IKHSAN", "SPORTS WAREHOUSE", "SW"],
    "channel_fr": ["FOOTBALL REPUBLIC", "FR"],
    "channel_factory": ["FACTORY STORE", "NISA"],
    "channel_lfc": ["LFC STORE", "LFC"],
}

TARGET_EVENT_ROWS = {
    "GLOBAL EVENT",
    "LOCAL EVENT",
    "FESTIVE SEASON",
    "CUTI SEKOLAH",
    "SALES SEASON",
    "TRADE MARKETING CAMPAIGN (AIS)",
    "MARKETING CAMPAIGN (AIS)",
}


def clean_cell(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).replace("\xa0", " ").strip()
    return text or None


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def build_merged_lookup(ws: Worksheet) -> dict[tuple[int, int], object]:
    lookup: dict[tuple[int, int], object] = {}
    for merged_range in ws.merged_cells.ranges:
        min_col, min_row, max_col, max_row = merged_range.bounds
        top_left = ws.cell(row=min_row, column=min_col).value
        for row in range(min_row, max_row + 1):
            for col in range(min_col, max_col + 1):
                lookup[(row, col)] = top_left
    return lookup


def get_cell(ws: Worksheet, merged_lookup: dict[tuple[int, int], object], row: int, col: int) -> str | None:
    raw = ws.cell(row=row, column=col).value
    if raw is None:
        raw = merged_lookup.get((row, col))
    return clean_cell(raw)


def parse_month_from_text(text: str | None) -> int | None:
    if not text:
        return None
    upper = normalize_text(text).upper().replace(".", " ")
    for token in re.findall(r"[A-Z]{3,9}", upper):
        if token in MONTH_LOOKUP:
            return MONTH_LOOKUP[token]
    return None


def parse_year_hint(file_name: str, default_year: int) -> int:
    years = re.findall(r"(20\d{2}|\d{2})", file_name)
    if not years:
        return default_year
    year_raw = years[0]
    if len(year_raw) == 2:
        return 2000 + int(year_raw)
    return int(year_raw)


def parse_numeric_year(year_text: str | None, fallback_year: int) -> int:
    if not year_text:
        return fallback_year
    value = int(year_text)
    if value < 100:
        return 2000 + value
    return value


def build_month_context(ws: Worksheet, merged_lookup: dict[tuple[int, int], object], header_row: int = 4) -> dict[int, int]:
    context: dict[int, int] = {}
    active_month: int | None = None
    for col in range(1, ws.max_column + 1):
        month_num = parse_month_from_text(get_cell(ws, merged_lookup, header_row, col))
        if month_num is not None:
            active_month = month_num
        if active_month is not None:
            context[col] = active_month
    return context


def safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def month_bounds(year: int, month: int) -> tuple[date, date]:
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)


def parse_partial_date(token: str, anchor_year: int, anchor_month: int | None) -> date | None:
    token = normalize_text(token).upper().replace(".", " ")

    match_slash = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})(?:\s*/\s*(\d{2,4}))?", token)
    if match_slash:
        day = int(match_slash.group(1))
        month = int(match_slash.group(2))
        year = parse_numeric_year(match_slash.group(3), anchor_year)
        return safe_date(year, month, day)

    match_word = re.search(r"(\d{1,2})\s*([A-Z]{3,9})(?:\s*(20\d{2}|\d{2}))?", token)
    if match_word:
        day = int(match_word.group(1))
        mon = MONTH_LOOKUP.get(match_word.group(2))
        if mon is None:
            return None
        year = parse_numeric_year(match_word.group(3), anchor_year)
        if anchor_month is not None and match_word.group(3) is None:
            if anchor_month >= 10 and mon <= 3:
                year += 1
            elif anchor_month <= 3 and mon >= 10:
                year -= 1
        return safe_date(year, mon, day)

    return None


def parse_date_range(text: str | None, anchor_month: int | None, anchor_year: int) -> tuple[date | None, date | None]:
    if not text:
        if anchor_month is None:
            return None, None
        return month_bounds(anchor_year, anchor_month)

    cleaned = normalize_text(text)
    normalized = re.sub(r"[\u2013\u2014]", "-", cleaned)

    direct_range = re.search(
        r"(\d{1,2}/\d{1,2}/\d{2,4})\s*-\s*(\d{1,2}/\d{1,2}/\d{2,4})",
        normalized,
        flags=re.IGNORECASE,
    )
    if direct_range:
        start_dt = parse_partial_date(direct_range.group(1), anchor_year, anchor_month)
        end_dt = parse_partial_date(direct_range.group(2), anchor_year, anchor_month)
        return start_dt, end_dt

    partial_range = re.search(
        r"(\d{1,2}/\d{1,2})\s*-\s*(\d{1,2}/\d{1,2})",
        normalized,
        flags=re.IGNORECASE,
    )
    if partial_range:
        start_dt = parse_partial_date(partial_range.group(1), anchor_year, anchor_month)
        end_dt = parse_partial_date(partial_range.group(2), anchor_year, anchor_month)
        return start_dt, end_dt

    if re.search(r"STARTS?\s+\d{1,2}/\d{1,2}(?:/\d{2,4})?", normalized, flags=re.IGNORECASE):
        token = re.search(r"(\d{1,2}/\d{1,2}(?:/\d{2,4})?)", normalized, flags=re.IGNORECASE)
        if token:
            start_dt = parse_partial_date(token.group(1), anchor_year, anchor_month)
            if start_dt is not None:
                return start_dt, start_dt

    tokens = re.findall(
        r"\d{1,2}\s*[A-Za-z]{3,9}(?:\s*(?:20\d{2}|\d{2}))?|\d{1,2}/\d{1,2}(?:/\d{2,4})?",
        normalized,
    )
    parsed = [parse_partial_date(tok, anchor_year, anchor_month) for tok in tokens]
    parsed = [d for d in parsed if d is not None]

    if parsed:
        return min(parsed), max(parsed)

    month_from_text = parse_month_from_text(normalized)
    if month_from_text is not None:
        return month_bounds(anchor_year, month_from_text)

    if anchor_month is not None:
        return month_bounds(anchor_year, anchor_month)

    return None, None


def classify_mechanic(mechanic_raw: str | None) -> dict[str, object]:
    text = (mechanic_raw or "").lower()

    discount_values = [int(x) for x in re.findall(r"(\d{1,3})\s*%", text)]
    max_discount_pct = max(discount_values) if discount_values else 0

    rm_values = [float(v) for v in re.findall(r"rm\s?(\d+(?:\.\d+)?)", text)]
    min_spend_amount = min(rm_values) if rm_values else 0.0

    matched_brands = [brand for brand in BRANDS if re.search(rf"\b{re.escape(brand)}\b", text)]

    return {
        "max_discount_pct": max_discount_pct,
        "has_free_gift": bool(re.search(r"free gift|\bgwp\b|complimentary|free tote|free bag", text)),
        "has_buy_x_get_y": bool(re.search(r"buy\s*\d+.*free|\bb1f1\b|buy\s*2.*free\s*1|buy\s*3.*free", text)),
        "has_min_spend": bool(re.search(r"rm\s?\d+", text)),
        "min_spend_amount": min_spend_amount,
        "has_tiered_reward": bool(re.search(r"tier\s*\d|tier\s*1|tier\s*2", text)),
        "has_combo_deal": bool(re.search(r"combo|bundle", text)),
        "is_clearance": bool(re.search(r"clearance|up\s*to\s*\d+\s*%", text)),
        "brand_flags": ",".join(sorted(matched_brands)),
    }


def map_channel_flag(channel: str | None) -> str | None:
    if not channel:
        return None
    upper = normalize_text(channel).upper()
    for flag, patterns in CHANNEL_PATTERNS.items():
        for pattern in patterns:
            if pattern in upper:
                return flag
    return None


@dataclass
class GeneralEvent:
    category: str
    text: str
    start_date: date | None
    end_date: date | None


def extract_general_events(ws: Worksheet, source_year: int) -> list[GeneralEvent]:
    merged_lookup = build_merged_lookup(ws)
    month_context = build_month_context(ws, merged_lookup, header_row=4)

    row_labels: dict[int, str] = {}
    for row in range(1, ws.max_row + 1):
        label = get_cell(ws, merged_lookup, row, 2)
        if label:
            row_labels[row] = normalize_text(label).upper()

    events: list[GeneralEvent] = []
    for row, label in row_labels.items():
        if label not in TARGET_EVENT_ROWS and "MARKETING CAMPAIGN" not in label and label != "PROMOTIONS":
            continue

        for col in range(3, ws.max_column + 1):
            cell_text = get_cell(ws, merged_lookup, row, col)
            if not cell_text:
                continue

            anchor_month = month_context.get(col)
            combined_text = cell_text
            if label == "FESTIVE SEASON" and row + 1 <= ws.max_row:
                next_label = row_labels.get(row + 1)
                if not next_label:
                    date_hint = get_cell(ws, merged_lookup, row + 1, col)
                    if date_hint:
                        combined_text = f"{cell_text} {date_hint}"

            start_dt, end_dt = parse_date_range(combined_text, anchor_month, source_year)
            events.append(
                GeneralEvent(
                    category=label,
                    text=combined_text,
                    start_date=start_dt,
                    end_date=end_dt,
                )
            )

    return events


def extract_general_promos(
    source_file: str,
    sheet_name: str,
    ws: Worksheet,
    source_year: int,
) -> list[dict[str, object]]:
    merged_lookup = build_merged_lookup(ws)
    month_context = build_month_context(ws, merged_lookup, header_row=4)

    promos: list[dict[str, object]] = []
    for row in range(1, ws.max_row + 1):
        label = get_cell(ws, merged_lookup, row, 2)
        if not label:
            continue
        label_upper = normalize_text(label).upper()
        if "MARKETING CAMPAIGN" not in label_upper and label_upper != "PROMOTIONS":
            continue

        channel = None
        if "(AIS)" in label_upper:
            channel = "AL-IKHSAN SPORTS"
        elif "(SW)" in label_upper:
            channel = "SPORTS WAREHOUSE BY AL-IKHSAN"
        elif "(FR)" in label_upper:
            channel = "FOOTBALL REPUBLIC"
        elif "NISA" in label_upper:
            channel = "FACTORY STORE"

        for col in range(3, ws.max_column + 1):
            text = get_cell(ws, merged_lookup, row, col)
            if not text:
                continue

            anchor_month = month_context.get(col)
            start_dt, end_dt = parse_date_range(text, anchor_month, source_year)
            promo_name = normalize_text(text.split("/")[0].split("\n")[0])

            if not promo_name and not text:
                continue

            promos.append(
                {
                    "source_file": source_file,
                    "sheet_name": sheet_name,
                    "channel": channel,
                    "promo_name": promo_name or "UNKNOWN_PROMO",
                    "start_date": start_dt,
                    "end_date": end_dt,
                    "mechanic_raw": text,
                }
            )

    return promos


def parse_promo_detail_sheet(
    source_file: str,
    sheet_name: str,
    ws: Worksheet,
    source_year: int,
) -> list[dict[str, object]]:
    merged_lookup = build_merged_lookup(ws)
    promo_columns: list[int] = []
    for col in range(1, ws.max_column + 1):
        if normalize_text(get_cell(ws, merged_lookup, 4, col)).upper() == "PROMOTION":
            promo_columns.append(col)

    records: list[dict[str, object]] = []
    for row in range(6, ws.max_row + 1):
        for promo_col in promo_columns:
            promo_name = get_cell(ws, merged_lookup, row, promo_col)
            month_text = get_cell(ws, merged_lookup, row, promo_col + 1)
            date_text = get_cell(ws, merged_lookup, row, promo_col + 2)
            mechanic_raw = get_cell(ws, merged_lookup, row, promo_col + 3)
            channel = get_cell(ws, merged_lookup, 5, promo_col)

            if not promo_name and not mechanic_raw:
                continue

            anchor_month = parse_month_from_text(month_text) or parse_month_from_text(date_text) or parse_month_from_text(mechanic_raw)
            start_dt, end_dt = parse_date_range(date_text or month_text or mechanic_raw, anchor_month, source_year)

            records.append(
                {
                    "source_file": source_file,
                    "sheet_name": sheet_name,
                    "channel": channel,
                    "promo_name": promo_name or "UNKNOWN_PROMO",
                    "start_date": start_dt,
                    "end_date": end_dt,
                    "mechanic_raw": mechanic_raw,
                }
            )

    return records


def parse_day_grid_sheet(
    source_file: str,
    sheet_name: str,
    ws: Worksheet,
    source_year: int,
) -> list[dict[str, object]]:
    merged_lookup = build_merged_lookup(ws)

    col_to_date: dict[int, date] = {}
    current_year = source_year
    prev_month: int | None = None

    for col in range(4, ws.max_column + 1):
        month_text = get_cell(ws, merged_lookup, 3, col)
        day_text = get_cell(ws, merged_lookup, 5, col)
        if not day_text:
            continue
        if not re.fullmatch(r"\d{1,2}", day_text):
            continue

        month_num = parse_month_from_text(month_text)
        explicit_year_match = re.search(r"(20\d{2}|\d{2})", month_text or "")
        if explicit_year_match:
            current_year = parse_numeric_year(explicit_year_match.group(1), current_year)

        if month_num is None:
            month_num = prev_month
        if month_num is None:
            continue

        if prev_month is not None and month_num < prev_month and not explicit_year_match:
            current_year += 1

        parsed_date = safe_date(current_year, month_num, int(day_text))
        if parsed_date is None:
            continue
        col_to_date[col] = parsed_date
        prev_month = month_num

    records: list[dict[str, object]] = []
    current_channel: str | None = None

    for row in range(6, ws.max_row + 1):
        row_marker = normalize_text(get_cell(ws, merged_lookup, row, 2))
        promo_name = get_cell(ws, merged_lookup, row, 3)

        if not promo_name:
            continue

        upper_promo_name = normalize_text(promo_name).upper()
        if upper_promo_name in {
            "AL-IKHSAN SPORTS",
            "SPORTS WAREHOUSE BY AL-IKHSAN",
            "FOOTBALL REPUBLIC",
            "FACTORY STORE",
            "LFC STORE",
        }:
            current_channel = promo_name
            continue

        active_cells: list[tuple[int, str]] = []
        for col, active_date in col_to_date.items():
            flag_text = get_cell(ws, merged_lookup, row, col)
            if flag_text:
                active_cells.append((col, flag_text))

        if not active_cells:
            continue

        active_dates = [col_to_date[col] for col, _ in active_cells]
        start_dt = min(active_dates)
        end_dt = max(active_dates)

        unique_notes = []
        for _, note in active_cells:
            note_clean = normalize_text(note)
            if note_clean and note_clean not in unique_notes:
                unique_notes.append(note_clean)
        mechanic_raw = " | ".join(unique_notes)

        if not promo_name and not mechanic_raw:
            continue

        if row_marker and not re.fullmatch(r"\d+", row_marker):
            continue

        records.append(
            {
                "source_file": source_file,
                "sheet_name": sheet_name,
                "channel": current_channel,
                "promo_name": promo_name,
                "start_date": start_dt,
                "end_date": end_dt,
                "mechanic_raw": mechanic_raw,
            }
        )

    return records


def detect_sheet_type(ws: Worksheet) -> str:
    merged_lookup = build_merged_lookup(ws)
    row4_values = [normalize_text(get_cell(ws, merged_lookup, 4, col)).upper() for col in range(1, ws.max_column + 1)]
    promo_count = sum(1 for value in row4_values if value == "PROMOTION")

    if promo_count >= 2:
        return "promo_detail"

    row5_col3 = normalize_text(get_cell(ws, merged_lookup, 5, 3)).upper()
    if row5_col3 == "PROMO":
        return "day_grid"

    return "general"


def parse_workbook(path: Path) -> tuple[list[dict[str, object]], list[GeneralEvent]]:
    wb = load_workbook(path, read_only=False, data_only=True)

    all_promos: list[dict[str, object]] = []
    all_events: list[GeneralEvent] = []
    default_year = parse_year_hint(path.name, 2025)

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        sheet_type = detect_sheet_type(ws)
        source_year = parse_year_hint(f"{path.name} {sheet_name}", default_year)

        if sheet_type == "promo_detail":
            all_promos.extend(parse_promo_detail_sheet(path.name, sheet_name, ws, source_year))
        elif sheet_type == "day_grid":
            all_promos.extend(parse_day_grid_sheet(path.name, sheet_name, ws, source_year))
        else:
            all_events.extend(extract_general_events(ws, source_year))
            all_promos.extend(extract_general_promos(path.name, sheet_name, ws, source_year))

    return all_promos, all_events


def resolve_input_files(raw_dir: Path) -> list[Path]:
    candidates = sorted(raw_dir.glob("*.xlsx"))
    selected = [
        p
        for p in candidates
        if "marketing" in p.name.lower() and "calendar" in p.name.lower() and ("2025" in p.name or "2026" in p.name)
    ]
    if selected:
        return selected
    return candidates


def build_weekly_promo_features(promos_df: pd.DataFrame) -> pd.DataFrame:
    week_index = pd.date_range(start="2024-01-01", end="2026-12-31", freq="W-MON")
    weekly = pd.DataFrame({"week_start": week_index})

    promo_rows = promos_df.copy()
    promo_rows["start_date"] = pd.to_datetime(promo_rows["start_date"], errors="coerce")
    promo_rows["end_date"] = pd.to_datetime(promo_rows["end_date"], errors="coerce")
    promo_rows["end_date"] = promo_rows["end_date"].fillna(promo_rows["start_date"])
    promo_rows = promo_rows.dropna(subset=["start_date", "end_date"])

    out_rows: list[dict[str, object]] = []
    for week_start in week_index:
        active = promo_rows[(promo_rows["start_date"] <= week_start) & (promo_rows["end_date"] >= week_start)]

        active_brands: set[str] = set()
        channel_flags = {key: 0 for key in CHANNEL_PATTERNS.keys()}

        for _, row in active.iterrows():
            for brand in str(row.get("brand_flags", "")).split(","):
                brand = brand.strip()
                if brand:
                    active_brands.add(brand)
            channel_flag = map_channel_flag(row.get("channel"))
            if channel_flag:
                channel_flags[channel_flag] = 1

        has_min_spend_active = active["has_min_spend"].astype(bool) if not active.empty else pd.Series(dtype=bool)
        min_spend = 0.0
        if not active.empty and has_min_spend_active.any():
            min_spend = float(active.loc[has_min_spend_active, "min_spend_amount"].min())

        out_rows.append(
            {
                "week_start": week_start,
                "n_promos_active": int(len(active)),
                "max_discount_pct": int(active["max_discount_pct"].max()) if not active.empty else 0,
                "has_free_gift": int(active["has_free_gift"].astype(bool).any()) if not active.empty else 0,
                "has_buy_x_get_y": int(active["has_buy_x_get_y"].astype(bool).any()) if not active.empty else 0,
                "has_min_spend": int(has_min_spend_active.any()) if not active.empty else 0,
                "min_spend_amount": min_spend,
                "has_tiered_reward": int(active["has_tiered_reward"].astype(bool).any()) if not active.empty else 0,
                "has_combo_deal": int(active["has_combo_deal"].astype(bool).any()) if not active.empty else 0,
                "is_clearance": int(active["is_clearance"].astype(bool).any()) if not active.empty else 0,
                "n_brands_on_promo": int(len(active_brands)),
                **channel_flags,
            }
        )

    weekly = pd.DataFrame(out_rows)
    return weekly


def overlap_week(week_start: date, start_dt: date | None, end_dt: date | None) -> bool:
    if start_dt is None or end_dt is None:
        return False
    week_end = week_start + timedelta(days=6)
    return not (week_end < start_dt or week_start > end_dt)


def extract_event_dates(events: list[GeneralEvent], keyword: str, exclude: str | None = None) -> list[date]:
    values: list[date] = []
    for event in events:
        text_upper = event.text.upper()
        if keyword in text_upper and (exclude is None or exclude not in text_upper):
            if event.start_date:
                values.append(event.start_date)
    return values


def build_calendar_features(weekly_df: pd.DataFrame, events: list[GeneralEvent]) -> pd.DataFrame:
    ramadan_periods = [e for e in events if "RAMADAN" in e.text.upper()]
    school_periods = [e for e in events if e.category == "CUTI SEKOLAH" or "CUTI" in e.text.upper()]
    festive_events = [e for e in events if e.category == "FESTIVE SEASON"]
    epl_events = [e for e in events if "EPL" in e.text.upper()]
    global_major = [e for e in events if "GLOBAL EVENT" in e.category and re.search(r"FIFA|OLYMPICS|COMMONWEALTH|ASIAN GAMES", e.text, flags=re.IGNORECASE)]
    local_races = [e for e in events if "LOCAL EVENT" in e.category and re.search(r"marathon|half marathon|\brun\b", e.text, flags=re.IGNORECASE)]

    # If EPL end is absent, assume season ends by next year's May 31.
    epl_periods: list[tuple[date, date]] = []
    for event in epl_events:
        if event.start_date is None:
            continue
        end_dt = event.end_date or event.start_date
        if end_dt == event.start_date:
            end_dt = date(event.start_date.year + 1, 5, 31)
        epl_periods.append((event.start_date, end_dt))

    raya_dates = extract_event_dates(events, "RAYA", exclude="HAJI")
    cny_dates = extract_event_dates(events, "CNY")

    school_open_dates: list[date] = []
    for event in events:
        if "SCHOOL OPENING" in event.text.upper() and event.start_date:
            school_open_dates.append(event.start_date)

    public_holiday_dates: list[date] = [
        event.start_date
        for event in festive_events
        if event.start_date is not None
    ]

    output = weekly_df.copy()
    for idx, row in output.iterrows():
        week_start = pd.to_datetime(row["week_start"]).date()
        week_end = week_start + timedelta(days=6)

        is_ramadan = any(overlap_week(week_start, e.start_date, e.end_date) for e in ramadan_periods)
        is_school_holiday = any(overlap_week(week_start, e.start_date, e.end_date) for e in school_periods)
        major_global_event = any(overlap_week(week_start, e.start_date, e.end_date) for e in global_major)
        local_race = any(overlap_week(week_start, e.start_date, e.end_date) for e in local_races)
        epl_active = any(not (week_end < start_dt or week_start > end_dt) for start_dt, end_dt in epl_periods)

        is_raya = any(abs((week_start - d).days) <= 7 for d in raya_dates)
        is_cny = any(abs((week_start - d).days) <= 7 for d in cny_dates)

        is_public_holiday = any(week_start <= d <= week_end for d in public_holiday_dates)
        is_back_to_school = any((d - timedelta(days=14)) <= week_start < d for d in school_open_dates)

        future_raya = [int((d - week_start).days) for d in raya_dates if d >= week_start]
        future_cny = [int((d - week_start).days) for d in cny_dates if d >= week_start]

        days_to_next_raya = 0 if is_raya else min(future_raya) if future_raya else 365
        days_to_next_cny = 0 if is_cny else min(future_cny) if future_cny else 365

        output.at[idx, "is_ramadan"] = int(is_ramadan)
        output.at[idx, "is_raya"] = int(is_raya)
        output.at[idx, "is_cny"] = int(is_cny)
        output.at[idx, "is_school_holiday"] = int(is_school_holiday)
        output.at[idx, "is_back_to_school"] = int(is_back_to_school)
        output.at[idx, "is_public_holiday"] = int(is_public_holiday)
        output.at[idx, "days_to_next_raya"] = int(min(days_to_next_raya, 365))
        output.at[idx, "days_to_next_cny"] = int(min(days_to_next_cny, 365))
        output.at[idx, "epl_season_active"] = int(epl_active)
        output.at[idx, "major_global_sport_event"] = int(major_global_event)
        output.at[idx, "local_race_week"] = int(local_race)

    return output


def add_lag_lead_features(weekly_df: pd.DataFrame) -> pd.DataFrame:
    df = weekly_df.sort_values("week_start").reset_index(drop=True).copy()

    df["n_promos_lag_1w"] = df["n_promos_active"].shift(1)
    df["n_promos_lag_2w"] = df["n_promos_active"].shift(2)
    df["max_discount_lag_1w"] = df["max_discount_pct"].shift(1)
    df["n_promos_lead_1w"] = df["n_promos_active"].shift(-1)
    df["post_promo_dip_flag"] = ((df["n_promos_lag_1w"] > 0) & (df["n_promos_active"] == 0)).astype(int)

    return df


def build_output_dataframe(promos: list[dict[str, object]], events: list[GeneralEvent]) -> tuple[pd.DataFrame, pd.DataFrame]:
    promo_df = pd.DataFrame(promos)
    if promo_df.empty:
        promo_df = pd.DataFrame(
            columns=[
                "source_file",
                "sheet_name",
                "channel",
                "promo_name",
                "start_date",
                "end_date",
                "mechanic_raw",
            ]
        )

    promo_df = promo_df.drop_duplicates(subset=["channel", "promo_name", "start_date", "end_date", "mechanic_raw"])
    promo_df = promo_df.reset_index(drop=True)
    promo_df.insert(0, "promo_id", [f"PROMO_{idx + 1:05d}" for idx in range(len(promo_df))])

    mechanic_features = promo_df["mechanic_raw"].apply(classify_mechanic).apply(pd.Series)
    promo_df = pd.concat([promo_df, mechanic_features], axis=1)

    weekly_df = build_weekly_promo_features(promo_df)
    weekly_df = build_calendar_features(weekly_df, events)
    weekly_df = add_lag_lead_features(weekly_df)

    numeric_cols = [col for col in weekly_df.columns if col != "week_start"]
    weekly_df[numeric_cols] = weekly_df[numeric_cols].fillna(0)

    int_cols = [
        "n_promos_active",
        "max_discount_pct",
        "has_free_gift",
        "has_buy_x_get_y",
        "has_min_spend",
        "has_tiered_reward",
        "has_combo_deal",
        "is_clearance",
        "n_brands_on_promo",
        "channel_ais",
        "channel_sw",
        "channel_fr",
        "channel_factory",
        "channel_lfc",
        "is_ramadan",
        "is_raya",
        "is_cny",
        "is_school_holiday",
        "is_back_to_school",
        "is_public_holiday",
        "days_to_next_raya",
        "days_to_next_cny",
        "epl_season_active",
        "major_global_sport_event",
        "local_race_week",
        "n_promos_lag_1w",
        "n_promos_lag_2w",
        "max_discount_lag_1w",
        "n_promos_lead_1w",
        "post_promo_dip_flag",
    ]
    for column in int_cols:
        weekly_df[column] = weekly_df[column].round(0).astype(int)
    weekly_df["min_spend_amount"] = weekly_df["min_spend_amount"].astype(float)

    ordered_columns = [
        "week_start",
        "n_promos_active",
        "max_discount_pct",
        "has_free_gift",
        "has_buy_x_get_y",
        "has_min_spend",
        "min_spend_amount",
        "has_tiered_reward",
        "has_combo_deal",
        "is_clearance",
        "n_brands_on_promo",
        "channel_ais",
        "channel_sw",
        "channel_fr",
        "channel_factory",
        "channel_lfc",
        "is_ramadan",
        "is_raya",
        "is_cny",
        "is_school_holiday",
        "is_back_to_school",
        "is_public_holiday",
        "days_to_next_raya",
        "days_to_next_cny",
        "epl_season_active",
        "major_global_sport_event",
        "local_race_week",
        "n_promos_lag_1w",
        "n_promos_lag_2w",
        "max_discount_lag_1w",
        "n_promos_lead_1w",
        "post_promo_dip_flag",
    ]

    weekly_df = weekly_df[ordered_columns].sort_values("week_start").reset_index(drop=True)
    weekly_df["week_start"] = pd.to_datetime(weekly_df["week_start"]).dt.strftime("%Y-%m-%d")

    return promo_df, weekly_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Al-Ikhsan marketing weekly features CSV.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("dataset/raw"),
        help="Folder containing input marketing calendar Excel files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("alikhsan_marketing_features_weekly.csv"),
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_files = resolve_input_files(args.raw_dir)

    if not input_files:
        raise FileNotFoundError(f"No Excel files found under {args.raw_dir}")

    all_promos: list[dict[str, object]] = []
    all_events: list[GeneralEvent] = []
    skipped_files: list[str] = []

    for file_path in input_files:
        try:
            workbook_promos, workbook_events = parse_workbook(file_path)
            all_promos.extend(workbook_promos)
            all_events.extend(workbook_events)
        except PermissionError:
            skipped_files.append(f"{file_path} (permission denied / file locked)")

    if not all_promos and not all_events:
        skipped = "\n".join(skipped_files) if skipped_files else "none"
        raise RuntimeError(f"Unable to parse any workbook. Skipped files:\n{skipped}")

    promo_df, weekly_df = build_output_dataframe(all_promos, all_events)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    weekly_df.to_csv(args.output, index=False)

    print(f"Output written to: {args.output}")
    print(f"Total weeks: {len(weekly_df)}")
    print(f"Total promos parsed: {len(promo_df)}")
    if skipped_files:
        print(f"Skipped files: {', '.join(skipped_files)}")
    print(f"Columns: {', '.join(weekly_df.columns.tolist())}")


if __name__ == "__main__":
    main()
