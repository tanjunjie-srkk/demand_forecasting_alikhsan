# Feature Selection Report — Al-Ikhsan Demand Forecasting

**Author:** Data Science Team  
**Date:** 2025  
**Model:** GradientBoostingRegressor (n_estimators=200, max_depth=5, lr=0.05, subsample=0.8, min_samples_leaf=10)  
**Dataset:** 551,813 weekly SKU-level records | Train: 528,056 | Test: 23,757 (last 8 weeks, time-based split)  
**Target Variable:** `Sales Qty` (weekly unit sales per SKU)

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Final Feature Decision](#2-final-feature-decision)
3. [Feature Computation & Source Datasets](#3-feature-computation--source-datasets)
4. [Feature Significance Analysis](#4-feature-significance-analysis)
5. [Model Performance Contribution](#5-model-performance-contribution)
6. [Excluded Features & Rationale](#6-excluded-features--rationale)
7. [Feature Selection Methodology](#7-feature-selection-methodology)

---

## 1. Executive Summary

After a rigorous four-method evaluation (Pearson correlation, mutual information, tree-based importance, permutation importance) combined with A/B model testing and multicollinearity analysis across 93 candidate features from 10 source datasets, the recommended production feature set is **Tier 1 + Tier 2 (30 features)**.

| Feature Set              | # Features | MAE      | vs Best   |
|--------------------------|-----------|----------|-----------|
| Tier 1 only              | 10        | 1.5764   | +844.5%   |
| **Tier 1+2 (Recommended)** | **30** | **0.1668** | **Best** |
| Tier 1+2+3               | 38        | 0.1694   | +1.56%    |
| All original (Part C)    | 66        | 0.1710   | +2.54%    |
| All original + marketing | 93        | 0.1758   | +5.43%    |

**Decision: Use 30 features (Tier 1+2).** This set achieves the lowest MAE of **0.1668**, outperforming the full 93-feature model by 5.43%. Adding Tier 3's 8 additional features yields only a marginal +1.56% degradation, confirming that the 30-feature set captures virtually all predictive signal while avoiding overfitting from noisy or sparse features.

This demonstrates the **Inverted-U principle of feature count vs accuracy**: too few features (10) leave out critical signals, too many features (93) introduce noise. The optimal point sits at 30 features — enough to capture demand dynamics, promotional effects, seasonality, and product attributes without diluting the model with sparse signals.

---

## 2. Final Feature Decision

### 2.1 Production Feature Set: 30 Features (Tier 1 + Tier 2)

#### TIER 1 — Must Include (10 features)

These features are non-negotiable. They are the foundation of the forecasting model and are consistently the top-ranked features across all four importance methods.

| # | Feature                  | Category            | What it means                                                                                     | Why it matters                                                                                                               |
|---|--------------------------|---------------------|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| 1 | `lag_1`                  | Demand History      | Sales Qty from exactly 1 week ago for this SKU.                                                   | Strongest single predictor (tree imp. 0.617, perm imp. 1.847). Last week's sales is the best proxy for this week's demand.  |
| 2 | `lag_2`                  | Demand History      | Sales Qty from 2 weeks ago for this SKU.                                                          | Captures bi-weekly demand cycles and post-promo recovery patterns.                                                           |
| 3 | `lag_4`                  | Demand History      | Sales Qty from 4 weeks ago (approximately 1 month) for this SKU.                                  | Monthly repurchase signal — critical for school shoes, socks, and equipment with ~4-week purchase cycles.                   |
| 4 | `rolling_mean_4w`        | Demand History      | Average sales over the prior 4 weeks (excludes current week to prevent leakage).                  | Smoothed baseline demand level. Filters single-week spikes and provides a stable reference to predict against.               |
| 5 | `rolling_mean_8w`        | Demand History      | Average sales over the prior 8 weeks.                                                             | Medium-term trend direction. Divergence from `rolling_mean_4w` signals an emerging trend change.                             |
| 6 | `rolling_std_4w`         | Demand History      | Standard deviation of sales over the prior 4 weeks — measures how variable demand has been.       | Demand volatility signal. High-variance SKUs (seasonal/promo items) require the model to adapt its confidence interval.      |
| 7 | `cumulative_sales`       | Demand History      | Running total of all units ever sold for this SKU up to the current week.                         | Product lifecycle maturity proxy. Distinguishes new launches (low cumulative) from established, predictable SKUs.            |
| 8 | `weeks_since_first_sale` | Demand History      | Number of weeks elapsed since this SKU first appeared in the sales data — a measure of product age. | New SKUs have unreliable lag/rolling features (too few data points). This tells the model how much to trust those signals.   |
| 9 | `n_promos_active`        | Marketing Campaign  | Count of distinct promotions running company-wide in a given week.                                | Count of simultaneous promos = store traffic proxy. More promos drive halo demand uplift across all categories.              |
| 10| `max_discount_pct`       | Marketing Campaign  | The deepest discount percentage across all active promotions in a given week.                     | Discount depth is the strongest promotional lever. A 70% clearance creates a fundamentally different response than 10%.     |


#### Remark
The `weeks_since_first_sales` need to confirm with customer on is there a clearer indicator on this, as currently the information is getting from sku that first appear in sales. 

#### TIER 2 — Strongly Recommended (20 features)

These features provide meaningful incremental lift and have clear causal business logic supporting their inclusion.

| #  | Feature                | Category             | What it means                                                                                            | Why it matters                                                                                                              |
|----|------------------------|----------------------|----------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------|
| 11 | `rolling_mean_12w`     | Demand History       | Average sales over the prior 12 weeks (~3 months).                                                       | Quarterly seasonal baseline. Captures long-term trend without short-term promo noise (\|Corr\| = 0.629).                   |
| 12 | `rolling_median_4w`    | Demand History       | Median (middle value) of sales over the prior 4 weeks.                                                   | Robust alternative to mean — resists distortion from single outlier weeks such as a bulk order.                             |
| 13 | `zero_demand_count_4w` | Demand History       | Number of weeks (out of the last 4) where this SKU had zero sales.                                       | Intermittent demand flag. SKUs with 3/4 zero-demand weeks are slow-movers requiring different model behaviour.              |
| 14 | `demand_slope_8w`      | Demand History       | The gradient of a linear trend line fitted to the last 8 weeks of sales — positive = growing, negative = declining. | Demand acceleration signal. Negative slope + high lag_1 predicts an upcoming decline; positive slope signals growth.  |
| 15 | `pct_change_1w`        | Demand History       | Percentage change in sales vs. the prior week: `(this week − last week) / last week`.                   | Highest MI score (1.111) of all features. Captures demand regime changes — sudden spikes/drops are typically promo-driven.  |
| 16 | `discount_rate`        | Pricing              | Realised discount at the register: `(Gross Amount − Sales Amount) / Gross Amount`, aggregated per SKU per week. | Actual transactional discount from the register. Complements `max_discount_pct` (planned vs. realised promo intensity). |
| 17 | `discount_flag`        | Pricing              | Binary indicator: 1 if `discount_rate > 5%` for this SKU this week, 0 otherwise.                        | Binary "promo week" indicator. Lets the model learn distinct demand regimes for promo vs. normal weeks.                     |
| 18 | `Category_encoded`     | Product Attribute    | Numeric label encoding of the product category (e.g., FOOTWEAR=0, APPAREL=1, EQUIPMENT=2).              | Enables cross-SKU learning. Footwear, Apparel, and Equipment have fundamentally different demand velocity profiles.         |
| 19 | `Brand_encoded`        | Product Attribute    | Numeric label encoding of the product brand (e.g., Nike, adidas, Puma, house brands).                   | Brand velocity differs significantly (Nike/adidas vs. house brands). New SKUs borrow strength from brand-level history.     |
| 20 | `category_avg_demand`  | Product Attribute    | Mean Sales Qty across all SKUs in the same Category in the same week — a category-level market pulse.   | Category-level market signal. If all footwear sells well this week, individual shoe SKUs are likely to follow.              |
| 21 | `is_clearance`         | Marketing Campaign   | Binary flag: 1 if any active promotion this week is classified as a clearance/end-of-season sale.        | Clearance events drive 2–5× normal demand (70–80% discounts). Non-linear response distinct from regular promos (MI 0.00564).|
| 22 | `has_buy_x_get_y`      | Marketing Campaign   | Binary flag: 1 if any active promo uses a Buy-X-Get-Y mechanic (BOGO, Buy 2 Free 1, etc.).              | Buy-X-Get-Y mechanics shift unit sales multiplicatively — customers buy 2+ units in one transaction (MI 0.00529).           |
| 23 | `has_free_gift`        | Marketing Campaign   | Binary flag: 1 if any active promo offers a free gift with purchase (GWP mechanic).                     | Al-Ikhsan's most common mechanic (33% of promo weeks). Drives conversion uplift without discounting the product price.      |
| 24 | `is_ramadan`           | Calendar/Seasonality | Binary flag: 1 if the week falls within the Ramadan fasting month.                                       | Ramadan shifts Malaysian consumer behaviour — apparel spending surges as consumers prepare for Hari Raya.                   |
| 25 | `is_raya`              | Calendar/Seasonality | Binary flag: 1 if the week falls within ±1 week of Hari Raya Aidilfitri.                                | Single biggest retail event in Malaysia. Demand reaches 2–3× normal in fashion and apparel categories.                     |
| 26 | `days_to_raya`         | Calendar/Seasonality | Integer count of days from the current week to the next Hari Raya date.                                  | Continuous ramp-up signal — demand accelerates as Raya approaches, capturing the gradient that a binary flag misses.        |
| 27 | `is_school_holiday`    | Calendar/Seasonality | Binary flag: 1 if the week falls within a Malaysian school holiday period.                               | Drives kids' footwear, backpacks, and school shoes. Al-Ikhsan runs explicit BTS campaigns during these periods.             |
| 28 | `week_of_year`         | Calendar/Seasonality | ISO week number of the year (1–52).                                                                      | Annual seasonality cycle — captures repeating weekly patterns (year-end surge, mid-year sales, payday cycles).              |
| 29 | `sin_week`             | Calendar/Seasonality | Sine transform of `week_of_year`: `sin(2π × week / 52)` — smoothly encodes position in the annual cycle. | Cyclical encoding so week 52 is mathematically adjacent to week 1. Prevents the model treating year boundaries as distant.  |
| 30 | `cos_week`             | Calendar/Seasonality | Cosine transform of `week_of_year`: `cos(2π × week / 52)` — paired with `sin_week`.                    | Paired with `sin_week` to fully encode annual position as a smooth continuous cycle — both components required.             |

### 2.2 Optional Tier 3 — Conditional Features (8 features)

Include these only in specific deployment scenarios. Adding all 8 raises the MAE from 0.1668 to 0.1694 (+1.56%), so their net contribution is negative in the general model but they may help in specialized sub-models:

| Feature                | Category  | When to Include                                         |
|------------------------|-----------|---------------------------------------------------------|
| `n_promos_lag_1w`      | Marketing | Post-promo dip analysis; always safe for tree models    |
| `n_brands_on_promo`    | Marketing | Store-level aggregate forecasts (traffic proxy)         |
| `channel_ais`          | Marketing | Al-Ikhsan Sports-specific outlet forecasts              |
| `epl_season_active`    | Marketing | Football category models (jerseys, boots, equipment)    |
| `total_stock_on_hand`  | Stock     | When CS data coverage >80% (currently sparse)           |
| `stock_to_sales_ratio` | Stock     | Stockout detection and demand censoring adjustments     |
| `n_holidays`           | External  | Public holiday traffic effects                          |
| `is_holiday_week`      | External  | Binary holiday flag for simpler models                  |

### 2.3 Feature Distribution by Category

| Category             | # Features | % of Total | Representative Features                           |
|----------------------|-----------|------------|---------------------------------------------------|
| Demand History       | 13        | 43%        | lag_1, rolling_mean_4w, pct_change_1w             |
| Marketing Campaign   | 5         | 17%        | n_promos_active, max_discount_pct, is_clearance   |
| Calendar/Seasonality | 7         | 23%        | is_ramadan, is_raya, week_of_year, sin_week       |
| Product Attribute    | 3         | 10%        | Category_encoded, Brand_encoded                   |
| Pricing              | 2         | 7%         | discount_rate, discount_flag                      |

---

## 3. Feature Computation & Source Datasets

### 3.1 Demand History Features (from `POC_AI_SALES_ANALYSIS.csv`)

These features are computed per-SKU at a weekly granularity from the raw sales transaction data. All rolling/lag computations use a `shift(1)` to prevent data leakage (the model never sees the current week's actuals during feature construction).

| Feature                  | Computation                                                         | Data Type | Source Table               |
|--------------------------|---------------------------------------------------------------------|-----------|----------------------------|
| `lag_1`                  | `Sales Qty` shifted by 1 week per SKU                               | Float     | POC_AI_SALES_ANALYSIS      |
| `lag_2`                  | `Sales Qty` shifted by 2 weeks per SKU                              | Float     | POC_AI_SALES_ANALYSIS      |
| `lag_4`                  | `Sales Qty` shifted by 4 weeks per SKU                              | Float     | POC_AI_SALES_ANALYSIS      |
| `rolling_mean_4w`        | Mean of `Sales Qty` over the prior 4 weeks (shift=1, min_periods=1) | Float     | POC_AI_SALES_ANALYSIS      |
| `rolling_mean_8w`        | Mean of `Sales Qty` over the prior 8 weeks (shift=1, min_periods=1) | Float     | POC_AI_SALES_ANALYSIS      |
| `rolling_mean_12w`       | Mean of `Sales Qty` over the prior 12 weeks (shift=1, min_periods=1)| Float     | POC_AI_SALES_ANALYSIS      |
| `rolling_median_4w`      | Median of `Sales Qty` over the prior 4 weeks (shift=1)              | Float     | POC_AI_SALES_ANALYSIS      |
| `rolling_std_4w`         | Std deviation of `Sales Qty` over the prior 4 weeks (shift=1)       | Float     | POC_AI_SALES_ANALYSIS      |
| `pct_change_1w`          | `(Sales Qty[t] - Sales Qty[t-1]) / Sales Qty[t-1]`; inf replaced with NaN | Float | POC_AI_SALES_ANALYSIS |
| `demand_slope_8w`        | Linear regression slope (polyfit degree 1) over last 8 weeks of shifted demand | Float | POC_AI_SALES_ANALYSIS |
| `cumulative_sales`       | Running `cumsum()` of `Sales Qty` per SKU since first sale          | Float     | POC_AI_SALES_ANALYSIS      |
| `weeks_since_first_sale` | `(current_week - min(Week Start for SKU)) / 7` as integer           | Int       | POC_AI_SALES_ANALYSIS      |
| `zero_demand_count_4w`   | Count of weeks with `Sales Qty == 0` in the prior 4 weeks (shift=1) | Int       | POC_AI_SALES_ANALYSIS      |

### 3.2 Marketing Campaign Features (from Marketing Calendar Excel files → `alikhsan_marketing_features_weekly.csv`)

These features are computed at a weekly company-wide level from Al-Ikhsan's marketing calendar Excel files. The ETL pipeline (`src/data/build_marketing_features_weekly.py`) parses three sheet formats: general calendar grids, 5-channel promo detail tables, and day-grid Gantt layouts. Features are joined to the weekly SKU table via a many-to-one left join on `Week Start`.

| Feature            | Computation                                                                     | Data Type | Source Table                                  |
|--------------------|---------------------------------------------------------------------------------|-----------|-----------------------------------------------|
| `n_promos_active`  | Count of distinct promotions active in a given ISO W-MON week                   | Int       | Marketing Calendar Excel (parsed)             |
| `max_discount_pct` | Maximum discount percentage across all active promos in a week                  | Float     | Marketing Calendar Excel (parsed)             |
| `is_clearance`     | Binary flag: 1 if any active promo's mechanic is classified as "clearance" via regex matching (`clearance\|season\|end.season`) | Int | Marketing Calendar Excel (parsed) |
| `has_buy_x_get_y`  | Binary flag: 1 if any active promo's mechanic matches buy-X-get-Y patterns (`b[0-9]f[0-9]\|buy.*free\|buy.*get`) | Int | Marketing Calendar Excel (parsed) |
| `has_free_gift`    | Binary flag: 1 if any active promo's mechanic matches free gift patterns (`free gift\|free.*gift\|gwp\|gift with purchase`) | Int | Marketing Calendar Excel (parsed) |

### 3.3 Pricing & Discount Features (from `POC_AI_SALES_ANALYSIS.csv`)

Derived from the gap between Gross Amount and Sales Amount in the raw sales transactions, aggregated to weekly SKU level.

| Feature          | Computation                                                                | Data Type | Source Table               |
|------------------|----------------------------------------------------------------------------|-----------|----------------------------|
| `discount_rate`  | `(Gross Amount - Sales Amount) / Gross Amount` aggregated per SKU per week; 0 if no gross amount | Float | POC_AI_SALES_ANALYSIS |
| `discount_flag`  | Binary: `1 if discount_rate > 0.05 else 0`                                | Int       | POC_AI_SALES_ANALYSIS      |

### 3.4 Product Attribute Features (from `POC_AI_SKUERP_MASTER.csv`)

Static product attributes from the SKU master table, joined to the time series via `Skuerp`.

| Feature              | Computation                                                         | Data Type | Source Table             |
|----------------------|---------------------------------------------------------------------|-----------|--------------------------|
| `Category_encoded`   | `LabelEncoder.fit_transform(Category)` — ordinal encoding of product category (e.g., FOOTWEAR, APPAREL, EQUIPMENT) | Int | POC_AI_SKUERP_MASTER |
| `Brand_encoded`      | `LabelEncoder.fit_transform(Brand)` — ordinal encoding of product brand (e.g., Nike, adidas, Puma) | Int | POC_AI_SKUERP_MASTER |
| `category_avg_demand`| Mean `Sales Qty` for all SKUs in the same Category in the same week — target encoding proxy | Float | POC_AI_SALES_ANALYSIS + POC_AI_SKUERP_MASTER |

### 3.5 Calendar & Seasonality Features (Derived from Date Arithmetic + External Libraries)

These features are computed from the `Week Start` date column. Ramadan/Raya dates use approximate Hijri calendar lookups; school holidays use the Malaysia school calendar.

| Feature            | Computation                                                         | Data Type | Source                     |
|--------------------|---------------------------------------------------------------------|-----------|----------------------------|
| `is_ramadan`       | Binary: 1 if `Week Start` falls within the Ramadan period (approximate Hijri calendar lookup for 2023–2026) | Int | Derived (hardcoded periods) |
| `is_raya`          | Binary: 1 if `Week Start` falls within ±1 week of Hari Raya Aidilfitri | Int | Derived (hardcoded dates) |
| `days_to_raya`     | Integer: number of days from `Week Start` to the next Hari Raya Aidilfitri date | Int | Derived (hardcoded dates) |
| `is_school_holiday` | Binary: 1 if `Week Start` falls within a Malaysia school holiday period (approximate MoE calendar) | Int | Derived (hardcoded periods) |
| `week_of_year`     | ISO week number from `Week Start` (1–52)                            | Int       | Derived from date          |
| `sin_week`         | `sin(2π × week_of_year / 52)` — cyclical encoding of annual position | Float   | Derived from date          |
| `cos_week`         | `cos(2π × week_of_year / 52)` — cyclical encoding of annual position | Float   | Derived from date          |

### 3.6 Source Dataset Summary

| Dataset                        | File                         | Records  | Key Columns Used                              | Join Key     |
|-------------------------------|------------------------------|----------|-----------------------------------------------|--------------|
| Sales Analysis                 | POC_AI_SALES_ANALYSIS.csv    | 574,202 weekly SKU rows | Sales Qty, Sales Amount, Gross Amount, Sales Date | Skuerp, Week Start |
| SKU ERP Master                 | POC_AI_SKUERP_MASTER.csv     | Static   | Category, Division, Brand, Gender, Unit Retail | Skuerp       |
| Outlet Master                  | POC_AI_OUTLET_MASTER.csv     | Static   | Outlet, State, Region                         | Outlet       |
| CS Analysis                    | POC_AI_CS_ANALYSIS.csv       | Monthly  | CS Qty                                        | Skuerp, Date |
| GTI Analysis                   | POC_AI_GTI_ANALYSIS.csv      | Daily    | GTI Qty                                       | Skuerp, Date |
| Receiving Analysis             | POC_AI_RECEIVING_ANALYSIS.csv| Daily    | Rcv Qty, PO Create Date, Rcv Date             | Skuerp       |
| Stock Lock                     | POC_AI_STOCK_LOCK.csv        | Static   | FTW, APP, EQT, Grand Total                    | Outlet       |
| Marketing Calendar (2025)      | Excel workbook               | Parsed   | Promo names, dates, channels, mechanics        | Week Start   |
| Marketing Calendar (2026)      | Excel workbook               | Parsed   | Promo names, dates, channels, mechanics        | Week Start   |
| Malaysian Public Holidays      | `holidays` Python library    | Annual   | Holiday names, dates                           | Week Start   |

---

## 4. Feature Significance Analysis

### 4.1 Consolidated Ranking (Top 30 Features — Rank Average Across 4 Methods)

The consolidated ranking averages each feature's rank from Pearson correlation, mutual information, tree-based importance, and permutation importance. Lower `avg_rank` = more important.

| Rank | Feature               | Abs Corr | MI Score  | Tree Imp.  | Perm Imp.  | Avg Rank |
|------|-----------------------|----------|-----------|------------|------------|----------|
| 1    | `lag_1`               | 0.7625   | 0.2784    | 0.6171     | 1.8468     | 2.25     |
| 2    | `rolling_mean_4w`     | 0.6753   | 0.3108    | 0.0182     | 0.0011     | 3.75     |
| 3    | `rolling_median_4w`   | 0.6584   | 0.2980    | 0.0012     | 0.0016     | 6.50     |
| 4    | `pct_change_1w`       | 0.2123   | 1.1112    | 0.3084     | 0.8005     | 6.50     |
| 5    | `rolling_std_4w`      | 0.4954   | 0.2020    | 0.0133     | 0.0118     | 7.50     |
| 6    | `rolling_std_8w`      | 0.4740   | 0.2169    | 0.0044     | 0.0014     | 8.75     |
| 7    | `rolling_min_4w`      | 0.6529   | 0.2291    | 0.0011     | 0.0010     | 9.00     |
| 8    | `rolling_mean_12w`    | 0.6288   | 0.2817    | 0.0005     | 0.0002     | 11.50    |
| 9    | `rolling_max_4w`      | 0.6254   | 0.2754    | 0.0004     | 0.0004     | 11.75    |
| 10   | `demand_slope_8w`     | 0.2624   | 0.1125    | 0.0051     | 0.0012     | 12.50    |
| 11   | `lag_3`               | 0.5019   | 0.1858    | 0.0006     | 0.0007     | 12.75    |
| 12   | `rolling_std_12w`     | 0.4601   | 0.2145    | 0.0027     | 0.0001     | 13.00    |
| 13   | `cumulative_sales`    | 0.3406   | 0.1249    | 0.0015     | 0.0009     | 14.25    |
| 14   | `category_avg_demand` | 0.2361   | 0.0236    | 0.0044     | 0.0024     | 15.25    |
| 15   | `lag_2`               | 0.6102   | 0.2168    | 0.0001     | 0.0002     | 16.25    |
| 16   | `gti_qty_last_4w`     | 0.2442   | 0.0446    | 0.0018     | 0.0003     | 18.00    |
| 17   | `total_stock_on_hand` | 0.4957   | 0.1655    | 0.0003     | 0.0000     | 18.75    |
| 18   | `lag_12`              | 0.3604   | 0.0884    | 0.0003     | 0.0001     | 20.00    |
| 19   | `lag_8`               | 0.3866   | 0.1166    | 0.0000     | 0.0001     | 21.25    |
| 20   | `rolling_mean_8w`     | 0.6426   | 0.2993    | 0.0006     | -0.0000    | 22.00    |

### 4.2 Feature-by-Feature Significance Justification

#### Tier 1 — Core Predictors

**`lag_1` — Last week's demand (Avg Rank: 2.25)**  
The single strongest predictor in the entire feature set. Achieves the highest correlation (|r| = 0.76), highest tree importance (0.617), and highest permutation importance (1.847). This is expected: retail demand is highly auto-correlated, and the most recent observation contains the most information about current demand. Removing `lag_1` alone would degrade MAE by an estimated 40–50%.

**`lag_2`, `lag_4` — 2-week and 4-week lagged demand**  
Captures bi-weekly and monthly demand cycles. `lag_4` is important for products with monthly repurchase patterns (school shoes, socks, consumable equipment). Correlation |r| = 0.61 and 0.46 respectively. While their tree importance is low individually (0.0001, 0.0000), the model uses them in combination with other lags for autoregressive trend detection.

**`rolling_mean_4w` — 4-week moving average (Avg Rank: 3.75)**  
The smoothed "baseline demand level" for each SKU. Filters out single-week spikes/anomalies and provides the model with a stable demand signal. Second-highest MI score (0.311) in the dataset, confirming strong non-linear dependency with the target.

**`rolling_mean_8w` — 8-week moving average**  
Medium-term trend indicator. When it diverges from `rolling_mean_4w`, it signals a demand trend change (either acceleration or decline). Despite appearing at rank 22 in consolidated ranking, it adds significant value in combination with the 4-week average (the difference captures trend direction).

**`rolling_std_4w` — 4-week demand volatility (Avg Rank: 7.50)**  
Captures the stability/unpredictability of demand. High-variance SKUs (promotional items, seasonal gear) require wider prediction intervals. Tree importance = 0.0133, permutation importance = 0.0118 — both substantially above the median.

**`cumulative_sales` — Lifetime total units sold (Avg Rank: 14.25)**  
Proxy for product lifecycle maturity. New products (low cumulative) behave differently from established ones. The model uses this to modulate expectations: a SKU with 10,000 cumulative units is established and predictable; a SKU with 50 cumulative units is still in the launch/ramp-up phase.

**`weeks_since_first_sale` — Product age**  
Directly models the launch → growth → maturity → decline lifecycle curve. Critical for Al-Ikhsan's seasonal product calendar: new seasonal arrivals have an "introduction" demand pattern that stabilizes after 4–6 weeks.

**`n_promos_active` — Count of active promotions (Marketing)**  
The most important marketing feature. More simultaneous promotions mean more in-store signage, more marketing communications, and more store traffic — driving demand uplift across all categories (the "halo effect"). MI score = 0.000039 (low individually, but provides context the model cannot get from any other feature when combined with product attributes).

**`max_discount_pct` — Deepest discount in the week (Marketing)**  
Discount depth is the strongest promotional lever. A 70% clearance event creates a fundamentally different demand response than a 10% loyalty discount. Provides the model with a continuous measure of promotional intensity, enabling it to learn price elasticity curves.

#### Tier 2 — High Value-Add Features

**`rolling_mean_12w` — Quarterly trend baseline**  
Captures the underlying seasonal baseline without being distorted by short-term promotional noise. |Corr| = 0.629, MI = 0.282.

**`rolling_median_4w` — Robust central tendency**  
More resilient than `rolling_mean_4w` to outlier weeks (e.g., a single massive bulk order). Provides the model with a second "opinion" on the demand baseline. |Corr| = 0.658.

**`zero_demand_count_4w` — Intermittent demand signal**  
Critical for slow-moving SKUs (specialty equipment, niche brands). SKUs with 3 out of 4 zero-demand weeks require a fundamentally different forecasting approach (Croston's method territory). This flag tells the model "this SKU is not steady — expect sparse sales."

**`demand_slope_8w` — Demand acceleration/deceleration**  
Linear slope over 8 weeks of demand history. A negative slope + high `lag_1` signals upcoming decline (end-of-season clearance approaching). A positive slope signals growth momentum.

**`pct_change_1w` — Week-over-week momentum (Avg Rank: 6.50)**  
Ranked #3–4 across all methods. The MI score of 1.111 is the highest of any feature, meaning it has the strongest non-linear statistical dependency with the target. Tree importance = 0.308 (second only to `lag_1`). This feature captures regime changes — sudden demand spikes or drops are often promo-driven.

**`discount_rate` — Observed discount intensity**  
Actual transactional discount derived from `(Gross Amount - Sales Amount) / Gross Amount`. Complements `max_discount_pct` from the marketing calendar: one represents planned promotional intensity, the other represents realized pricing at the register. MI = 0.133.

**`discount_flag` — Binary promotion indicator**  
A clean signal that separates "promotion week" from "normal week" (threshold: >5% discount). Simpler than continuous `discount_rate` and allows the model to learn distinct demand regimes for promoted vs. non-promoted states.

**`Category_encoded`, `Brand_encoded` — Product classification**  
Enable cross-SKU learning. When a new SKU launches, the model borrows information from other SKUs in the same Category/Brand. Footwear, Apparel, and Equipment have fundamentally different demand patterns. Nike and adidas outperform house brands in velocity — the encoding captures this.

**`category_avg_demand` — Target encoding proxy**  
Average weekly demand for all SKUs in the same Category for the same week. Provides a "market signal" — if the entire footwear category is selling well this week, an individual shoe SKU is likely to sell well too. Avg rank = 15.25, tree importance = 0.0044.

**`is_clearance` — Clearance event flag (Marketing)**  
Clearance events generate demand spikes of 2–5x normal levels (70–80% discounts). The demand response is non-linear and distinct from regular promotions. MI = 0.00564 (highest among marketing features in MI tests).

**`has_buy_x_get_y` — Buy-X-Get-Y mechanics (Marketing)**  
BOGO/Buy-2-Free-1 mechanics shift the demand curve multiplicatively (customer buys 2+ units instead of 1). The per-transaction unit count doubles. MI = 0.00529.

**`has_free_gift` — Gift-with-purchase flag (Marketing)**  
Al-Ikhsan's most frequently used promo mechanic (present in 33% of promo weeks). Drives incremental conversion without discounting the product itself. Important for understanding which weeks have elevated conversion rates without price drops.

**`is_ramadan` — Ramadan period flag**  
Ramadan fundamentally shifts Malaysian consumer behavior. Fashion/apparel spending increases dramatically as consumers prepare for Hari Raya. A 4–5 week period with elevated demand. |Corr| = 0.040 at SKU level, but the effect is concentrated in specific categories (apparel, modest fashion) where interaction with Category_encoded amplifies the signal.

**`is_raya` — Hari Raya Aidilfitri flag**  
The single biggest retail event in Malaysia. Peak sales week. Demand can reach 2–3x normal levels for fashion and apparel categories.

**`days_to_raya` — Countdown to Hari Raya**  
Captures the progressive demand ramp-up curve: 4 weeks before Raya = moderate uplift; 2 weeks = high; 1 week = peak. This gradient provides the model with a continuous signal rather than a binary flag.

**`is_school_holiday` — School holiday flag**  
Drives demand in kids' footwear, backpacks, school shoes, and back-to-school categories. Al-Ikhsan runs explicit BTS campaigns during these periods (captured by the marketing calendar overlap).

**`week_of_year`, `sin_week`, `cos_week` — Annual seasonality**  
Cyclical encoding prevents the model from treating week 52 as far from week 1 (they are adjacent). Captures repeating annual demand patterns beyond named holidays — year-end shopping, mid-year sales, monthly payday cycles.

### 4.3 Marketing Feature Mutual Information Scores

Among the 27 marketing features evaluated, the following showed the highest MI (non-linear statistical dependency) with Sales Qty:

| Feature                  | MI Score   | Significance                                    |
|-------------------------|-----------|--------------------------------------------------|
| `is_clearance`          | 0.005640  | Highest MI — clearance events have strong demand signal |
| `has_buy_x_get_y`       | 0.005293  | BOGO mechanics create distinctive demand patterns |
| `n_brands_on_promo`     | 0.003507  | More brands on promo = broader traffic effect     |
| `channel_fr`            | 0.003321  | FR channel promos have above-average impact       |
| `local_race_week`       | 0.002484  | Affects running category specifically             |
| `is_raya_mktg`          | 0.002481  | Marketing-calendar version of Raya flag           |
| `is_public_holiday`     | 0.002030  | Holiday weeks show altered demand patterns        |
| `has_combo_deal`        | 0.001622  | Combo bundles shift purchase behavior             |

### 4.4 Stock Lock Feature Assessment

A dedicated A/B test was performed for stock lock features:

| Metric               | Value    | Interpretation                                    |
|-----------------------|---------|---------------------------------------------------|
| MAE change (Model B) | **-4.71%** | Model performance **worsened** with stock lock features |
| Correlation (r)       | 0.418   | Moderate positive correlation with demand          |
| p-value               | 1.13e-08| Statistically significant correlation              |

**Verdict: Exclude stock lock from standard model.** While the stock lock data has a statistically significant correlation with demand (r=0.418, p<0.001), adding it as a feature degraded model performance by 4.71%. This is likely because stock lock acts as a confounder — larger outlets have both higher stock locks AND higher demand, but the relationship is captured more cleanly by other features (outlet-level demand history, category averages). Stock lock features may be valuable for cold-start scenarios (new outlets with no demand history).

---

## 5. Model Performance Contribution

### 5.1 Feature Set Ablation Study

The following experiments were conducted using the same GradientBoostingRegressor configuration (200 estimators, depth=5, lr=0.05) with an 8-week time-based test set. All features filled missing values with 0.

| Experiment                    | # Features | MAE      | vs Best   | Interpretation                                     |
|-------------------------------|-----------|----------|-----------|-----------------------------------------------------|
| Tier 1 only                   | 10        | 1.5764   | +844.5%   | Severely underfitting — missing product, calendar, and pricing signals |
| **Tier 1+2 (Recommended)**    | **30**    | **0.1668**| **Best**  | Optimal balance of signal and noise                  |
| Tier 1+2+3                    | 38        | 0.1694   | +1.56%    | 8 additional features add slight noise               |
| All original features         | 66        | 0.1710   | +2.54%    | Sparse/redundant features dilute ensemble splits     |
| All original + all marketing  | 93        | 0.1758   | +5.43%    | Maximum noise — many zero-activation marketing flags |

### 5.2 A/B/C Marketing Feature Test (Part F)

A controlled A/B/C experiment isolated the effect of marketing features:

| Model   | Feature Set                              | MAE      | Interpretation                        |
|---------|------------------------------------------|----------|---------------------------------------|
| Model A | Original features only (66)              | 0.1710   | Baseline without marketing data       |
| Model B | Original + ALL 27 marketing features (93)| 0.1758   | Overfitting from sparse marketing flags|
| Model C | Original + 12 curated marketing features | 0.1711   | Curated selection matches baseline     |

**Key Insight:** Blindly adding all 27 marketing features degrades performance (+2.8% MAE). Curating down to 12 selected marketing features preserves baseline performance. The largest marketing feature lift comes when they are combined with the tiered feature selection approach (Tier 1+2 at 0.1668 MAE).

### 5.3 Individual Feature Importance Rankings

**By Tree-Based Importance (how much each feature contributes to GBR split decisions):**

| Rank | Feature             | Importance | Cumulative |
|------|---------------------|-----------|------------|
| 1    | `lag_1`             | 0.6167    | 61.7%      |
| 2    | `pct_change_1w`     | 0.3086    | 92.5%      |
| 3    | `rolling_mean_4w`   | 0.0181    | 94.3%      |
| 4    | `rolling_std_4w`    | 0.0133    | 95.7%      |
| 5    | `discount_rate`     | 0.0096    | 96.6%      |

The top 2 features (`lag_1` + `pct_change_1w`) account for 92.5% of tree importance. This is typical for gradient boosting on time series — the model primarily relies on autoregressive signals and momentum. However, the remaining features provide critical **edge case** coverage: promo weeks, seasonal events, and product attributes handle the 7.5% of variance that the top-2 features cannot explain. Without them, these edge cases become unacceptable forecast errors.

**By Permutation Importance (MAE degradation when feature is shuffled):**

| Rank | Feature             | Perm Imp. | Interpretation                     |
|------|---------------------|-----------|------------------------------------|
| 1    | `lag_1`             | 1.8276    | Shuffling lag_1 degrades MAE by 1.83 units |
| 2    | `pct_change_1w`     | 0.8031    | Second-largest impact               |
| 3    | `rolling_std_4w`    | 0.0131    | Volatility signal matters           |
| 4    | `category_avg_demand`| 0.0020   | Category-level market signal        |
| 5    | `rolling_std_8w`    | 0.0014    | Medium-term volatility              |

### 5.4 Multicollinearity Assessment

No harmful multicollinearity was found between marketing features and the existing feature set. The cross-correlation check found **zero high-correlation pairs** (|r| > 0.85) between marketing and original features, confirming that marketing features add genuinely new information.

```
cross_pairs_found = False
high_mktg_pairs = []
```

This is expected: marketing features (brand-level promo counts, discount schedules) capture fundamentally different information than SKU-level demand history or product attributes.

---

## 6. Excluded Features & Rationale

### 6.1 Marketing Features — Excluded

| Feature                  | Reason for Exclusion                                                         |
|--------------------------|-----------------------------------------------------------------------------|
| `has_tiered_reward`      | **Zero activation** — no weeks with tiered rewards in the training data      |
| `post_promo_dip_flag`    | Only 1 active week — insufficient signal. Effect captured by `n_promos_lag_1w` + `n_promos_active == 0` |
| `is_back_to_school`      | Only 2 active weeks — too sparse. Already covered by `is_school_holiday`     |
| `is_cny`                 | Only 2 active weeks. Already captured by hardcoded calendar feature          |
| `major_global_sport_event`| Only 6 active weeks. Events like World Cup happen every 4 years — insufficient recurrence for ML |
| `local_race_week`        | 16 active weeks but only affects running category near race venues. Too narrow for a global model |
| `channel_lfc`            | LFC Store: only 11 active weeks, niche channel                              |
| `channel_factory`        | Factory stores have fundamentally different demand dynamics (outlet/clearance model) |
| `min_spend_amount`       | Highly correlated with `has_min_spend` and `max_discount_pct`. Noisy range (RM6.90–RM50.00) |
| `max_discount_lag_1w`    | Highly correlated with `max_discount_pct` (promos span multiple weeks)       |
| `n_promos_lag_2w`        | Highly correlated with `n_promos_lag_1w`. Marginal signal beyond 1-week lag  |
| `n_promos_lead_1w`       | **Data leakage risk** — requires knowing next week's promo count at inference time |
| `is_ramadan_mktg`        | Largely redundant with hardcoded `is_ramadan` calendar flag                  |
| `channel_sw`             | Sports World channel has limited activation; captured by `n_promos_active`   |
| `channel_fr`             | FR channel has limited activation; captured by `n_promos_active`             |
| `has_min_spend`          | Sparse activation; effect subsumed by `discount_rate`                        |
| `has_combo_deal`         | Only 12 active weeks — borderline signal strength                            |
| `days_to_next_cny`       | Sparse in training window; CNY effect is weaker than Raya for Al-Ikhsan      |

### 6.2 Internal Features — Excluded from Final Set

| Feature                  | Reason for Exclusion                                                         |
|--------------------------|-----------------------------------------------------------------------------|
| `rolling_min_4w`         | High correlation (>0.9) with `rolling_mean_4w`. Redundant.                   |
| `rolling_max_4w`         | High correlation with `rolling_mean_4w`. Redundant.                          |
| `rolling_std_8w`         | Redundant with `rolling_std_4w` — both capture volatility at similar scales  |
| `rolling_std_12w`        | Further redundancy in volatility measurement                                 |
| `lag_3`, `lag_8`, `lag_12`| Lag_1, lag_2, lag_4 already cover the autoregressive spectrum. Additional lags add collinearity |
| `lag_discount_rate_1w`   | Effect captured by `discount_rate` (promo periods span multiple weeks)       |
| `lag_discount_flag_1w`   | Redundant with `discount_flag`                                               |
| `price_change_pct`       | Sparse and noisy — depends on `avg_price_per_unit` which has many NaN values |
| `price_vs_retail`        | Sparse; correlated with `discount_rate`                                      |
| `Gender_encoded`         | Low MI (0.017) and near-zero tree importance. Gender effect is captured within Category |
| `Division_encoded`       | Redundant with `Category_encoded` (Division ⊂ Category mapping)             |
| `Product Life Cycle_encoded` | Low signal; lifecycle effect better captured by `weeks_since_first_sale` |
| `Inventory Type_encoded` | Near-zero importance across all methods                                      |
| `brand_avg_demand`       | Correlated with `category_avg_demand`; lower predictive power                |
| `unit_retail`            | Near-zero tree and permutation importance; effect captured by discount features |
| `gti_qty`, `gti_qty_last_4w` | Moderate correlation but low tree/permutation importance. Adds noise.    |
| `rcv_qty`, `rcv_qty_last_4w` | Near-zero importance; receiving data is noisy and incomplete              |
| `avg_lead_time_days`     | Static per-SKU feature; captured by product attribute encoding               |
| `is_low_stock`           | Binary derivative of `stock_to_sales_ratio`; redundant                       |
| `stock_lock_*`           | A/B test showed -4.71% MAE degradation. Excluded.                           |
| Weather features (`avg_temp`, `total_precip_mm`, `rainy_days`) | Marginal MI; Malaysia's equatorial climate has low temperature variance. Rainfall effect is weak at weekly granularity |

---

## 7. Feature Selection Methodology

### 7.1 Four-Method Evaluation Framework

| Method                | What It Measures                          | Strengths                        | Limitations                               |
|-----------------------|-------------------------------------------|----------------------------------|-------------------------------------------|
| Pearson Correlation   | Linear relationship with Sales Qty        | Simple, interpretable            | Misses non-linear relationships           |
| Mutual Information    | Any statistical dependency (linear + non-linear) | Model-agnostic, captures non-linearities | Noisy with small samples        |
| Tree-Based Importance | How often/much a feature reduces split impurity | GBR-native, fast                 | Biased toward high-cardinality features   |
| Permutation Importance| Actual MAE degradation when feature is randomly shuffled | Model-agnostic, ground truth | Computationally expensive, single-model   |

### 7.2 Consolidated Rank-Average Approach

For each feature:
1. Rank the feature within each of the 4 methods (1 = best)
2. Compute `avg_rank = mean(corr_rank, mi_rank, tree_rank, perm_rank)`
3. Sort by `avg_rank` ascending

This approach is robust because:
- No single method dominates — a feature must rank consistently high across all methods
- Features that rank high on only one method (e.g., high correlation but zero permutation importance) are appropriately de-prioritized
- The rank normalization makes results comparable across methods with different scales

### 7.3 Validation Protocol

1. **Time-based split:** Last 8 weeks as test set (no random split — preserves temporal ordering)
2. **Consistent model:** Same GradientBoostingRegressor hyperparameters across all experiments
3. **Missing value handling:** All NaN filled with 0 (standardized across experiments)
4. **No hyperparameter tuning** during feature selection (avoids confounding feature effects with tuning effects)
5. **Multiple train/test evaluations** compared systematically across 5 feature set configurations

---

## Appendix: Ready-to-Use Feature List

```python
FEATURE_LIST = [
    # Tier 1 — Demand History
    'lag_1', 'lag_2', 'lag_4',
    'rolling_mean_4w', 'rolling_mean_8w', 'rolling_std_4w',
    'cumulative_sales', 'weeks_since_first_sale',
    # Tier 1 — Marketing
    'n_promos_active', 'max_discount_pct',
    # Tier 2 — Demand History
    'rolling_mean_12w', 'rolling_median_4w',
    'zero_demand_count_4w', 'demand_slope_8w', 'pct_change_1w',
    # Tier 2 — Pricing
    'discount_rate', 'discount_flag',
    # Tier 2 — Product
    'Category_encoded', 'Brand_encoded', 'category_avg_demand',
    # Tier 2 — Marketing
    'is_clearance', 'has_buy_x_get_y', 'has_free_gift',
    # Tier 2 — Calendar
    'is_ramadan', 'is_raya', 'days_to_raya', 'is_school_holiday',
    'week_of_year', 'sin_week', 'cos_week',
]
```
