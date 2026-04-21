"""
Build Outlet Static Feature Dataset
=====================================
Generates a static, one-row-per-outlet feature table for the Al-Ikhsan
demand forecasting pipeline.

Output: dataset/external/outlet_features.csv

Feature columns produced:
  - outlet_code      : join key (matches `Outlet` column in sales data)
  - state            : raw state string from outlet_master
  - region           : 5-region grouping (North / Central / South / East Coast / East Malaysia)
  - outlet_type      : shop category / type (from outlet_master)
  - state_encoded    : LabelEncoder integer — stable sort order
  - region_encoded   : LabelEncoder integer — stable sort order
  - outlet_type_encoded : LabelEncoder integer — stable sort order

All features are static (known at planning time) — zero leakage risk.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "dataset" / "v2"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "external"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "outlet_features.csv"

# ── Region mapping (Malaysian states → 5 macro-regions) ──────────────────────
STATE_TO_REGION: dict[str, str] = {
    # Central
    "Selangor":         "Central",
    "Kuala Lumpur":     "Central",
    "W.P. Kuala Lumpur": "Central",
    "Putrajaya":        "Central",
    "W.P. Putrajaya":   "Central",
    # North
    "Penang":           "North",
    "P. Pinang":        "North",
    "P.Pinang":         "North",
    "Pulau Pinang":     "North",
    "Kedah":            "North",
    "Perlis":           "North",
    "Perak":            "North",
    # South
    "Johor":            "South",
    "Melaka":           "South",
    "Negeri Sembilan":  "South",
    # East Coast
    "Kelantan":         "East Coast",
    "Terengganu":       "East Coast",
    "Pahang":           "East Coast",
    # East Malaysia
    "Sabah":            "East Malaysia",
    "Sarawak":          "East Malaysia",
    "Labuan":           "East Malaysia",
    "W.P. Labuan":      "East Malaysia",
}

# Stable label order ensures consistent encoded values across runs
REGION_ORDER   = ["Central", "East Coast", "East Malaysia", "North", "South"]
STATE_ORDER    = sorted(STATE_TO_REGION.keys())


def build_outlet_features(outlet_master_path: Path | str) -> pd.DataFrame:
    """
    Build the outlet static feature dataframe.

    Parameters
    ----------
    outlet_master_path : path to POC_AI_OUTLET_MASTER.csv

    Returns
    -------
    pd.DataFrame with one row per unique outlet code
    """
    outlet_master = pd.read_csv(outlet_master_path)

    # Identify the outlet identifier column
    outlet_col = next(
        (c for c in outlet_master.columns if c.strip().lower() in ("outlet", "outlet_code", "outlet code")),
        outlet_master.columns[0],
    )

    # Identify state and outlet-type columns (case-insensitive fallback)
    col_map = {c.strip().lower(): c for c in outlet_master.columns}
    state_col       = col_map.get("state",         col_map.get("negeri", None))
    outlet_type_col = col_map.get("shop category", col_map.get("outlet type",
                      col_map.get("kluster",       col_map.get("store banner", None))))

    if state_col is None:
        raise KeyError(
            "Could not locate a 'State' column in outlet_master. "
            f"Available columns: {list(outlet_master.columns)}"
        )
    if outlet_type_col is None:
        raise KeyError(
            "Could not locate an outlet-type column (Shop Category / Kluster / Store Banner) "
            f"in outlet_master. Available columns: {list(outlet_master.columns)}"
        )

    features = outlet_master[[outlet_col, state_col, outlet_type_col]].copy()
    features.columns = ["outlet_code", "state", "outlet_type"]
    features = features.drop_duplicates(subset=["outlet_code"]).reset_index(drop=True)

    # Derive region — case-insensitive, punctuation-normalised lookup
    _upper_map = {
        k.upper().replace(".", "").replace(" ", "").strip(): v
        for k, v in STATE_TO_REGION.items()
    }

    def _map_region(raw: str) -> str:
        if not isinstance(raw, str):
            return "Unknown"
        key = raw.strip().upper().replace(".", "").replace(" ", "")
        if key in _upper_map:
            return _upper_map[key]
        # Substring fallback
        for abbrev, region in _upper_map.items():
            if abbrev and (abbrev in key or key in abbrev):
                return region
        return "Unknown"

    features["region"] = features["state"].apply(_map_region)

    unmapped = features.loc[features["region"] == "Unknown", "state"].unique()
    if len(unmapped) > 0:
        print(f"  ⚠ {len(unmapped)} state value(s) not in STATE_TO_REGION — mapped to 'Unknown':")
        for s in unmapped:
            print(f"    • '{s}'")

    # Fill missing values
    features["state"]       = features["state"].fillna("Unknown").str.strip()
    features["outlet_type"] = features["outlet_type"].fillna("Unknown").str.strip()

    # Label encoding with stable sort order
    def _encode_with_order(series: pd.Series, order: list[str]) -> pd.Series:
        known  = [v for v in order if v in series.unique()]
        unseen = sorted(v for v in series.unique() if v not in order)
        vocab  = known + unseen
        mapping = {v: i for i, v in enumerate(vocab)}
        return series.map(mapping).fillna(len(vocab)).astype(int)

    features["state_encoded"]       = _encode_with_order(features["state"],       STATE_ORDER)
    features["region_encoded"]      = _encode_with_order(features["region"],      REGION_ORDER)
    features["outlet_type_encoded"] = _encode_with_order(
        features["outlet_type"],
        sorted(features["outlet_type"].unique().tolist()),
    )

    return features


def main() -> None:
    outlet_master_path = DATA_DIR / "POC_AI_OUTLET_MASTER.csv"
    if not outlet_master_path.exists():
        sys.exit(f"File not found: {outlet_master_path}")

    print("Building outlet static features...")
    features = build_outlet_features(outlet_master_path)

    features.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(features)} outlet rows → {OUTPUT_PATH}")
    print(features.head())
    print(features.dtypes)


if __name__ == "__main__":
    main()
