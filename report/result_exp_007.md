# EXP-008: Quarterly Planning Forecast — Q1 & Q2 2027 (6-Month-Ahead Bulk Ordering)

> **Experiment:** EXP-008  
> **Date:** 2026-04-17  
> **Author:** Tan Jun Jie  
> **Pipeline Version:** Al-Ikhsan Quarterly Forecasting v1 (standalone, separate from weekly LGBM pipeline)  
> **Status:** Completed — Production-Ready for Procurement

---

## 1. Experiment Setup

### 1.1 Parameter Table

| Parameter | Value |
|---|---|
| Aggregation level | Quarterly × Category (aggregated across all outlets) |
| Target variable | Total sales quantity (units) per quarter |
| Forecast targets | Q1 2027 (Jan–Mar) and Q2 2027 (Apr–Jun) |
| Forecast horizon | 6 months ahead (Q1), 9 months ahead (Q2) |
| Data range | Q4 2022 – Q1 2026 (14 quarters) |
| Categories | 6 core: FOOTBALL, TRAINING, SANDAL, RUNNING, KIDS, LIFESTYLE |
| Outlets (raw) | 234 unique outlets in dataset |
| Outlets (active) | 193 with sales in at least 2 of the last 4 quarters |
| Methods tested | 9 forecasting methods (see Section 2.5) |
| Validation strategy | Leave-one-year-out backtesting (3 folds for Q1, 2 folds for Q2) |
| Primary metric | WMAPE (Weighted Mean Absolute Percentage Error) |
| Key decision metric | Forecast Value Added (FVA) vs Seasonal Naive |
| Final output grain | Category level (forecasts) + Outlet × Category (disaggregated) |
| Confidence intervals | 90% CI from backtest residual standard deviation |

### 1.2 Why This Experiment Exists

The existing weekly LightGBM forecasting pipeline (EXP-001 through EXP-006) predicts demand at weekly granularity using recursive multi-step forecasting. However, bulk purchasing decisions for Q1 2027 need to be placed ~6 months in advance (around mid-2026). Predicting Q1 2027 from the weekly model would require ~39 recursive steps, and empirical evidence from the pipeline shows that accuracy degrades below actionable threshold (WMAPE >30%) by step 8. By step 39, the forecast is noise.

This experiment builds a **separate quarterly forecasting model** that makes a single direct prediction per target quarter, avoiding recursive error accumulation entirely. The trade-off is coarser granularity (quarterly, not weekly; category, not SKU) — but for bulk purchasing and supplier negotiation, quarterly category-level estimates with outlet disaggregation are sufficient.

### 1.3 Data Integrity Note

An earlier version of this experiment (EXP-007/007b) operated with incomplete Q1 2026 data — the raw data only contained 4 weeks of Q1 2026 instead of the full 13 weeks. This caused Q1 2026 values to appear ~70–80% lower than expected. EXP-008 was rebuilt from scratch after complete Q1 2026 data became available. The notebook includes a defensive completeness check (Cell 2.3) that verifies all 6 categories have ≥10 weeks in Q1 2026 before proceeding.

---

## 2. Methodology — Forecasting Methods Tested

### 2.1 Why We Tested 9 Methods

With only 14 quarters of data per category (and only 4 Q1 observations per category), no single method is guaranteed to be best. The forecasting literature consistently shows that the best method depends on the specific characteristics of the data — trend strength, seasonal stability, noise level, and data volume.

Rather than guessing which method would work, we tested 9 methods ranging from trivially simple to moderately complex, and let the backtest decide. This follows the Forecast Value Added (FVA) framework (Gilliland, 2010): every method must prove it adds value over the simplest alternative (Seasonal Naive). If it can't, we use the simpler method.

The 9 methods fall into three families:

**Family A — Same-Quarter Methods (use only Q1 history to predict Q1):**
These methods compare like with like. They only look at historical Q1 values to predict Q1 2027. The advantage is simplicity and directness. The disadvantage is that with only 4 Q1 observations, the estimates are data-starved.

**Family B — Full-Series Methods (use all 14 quarters to predict Q1):**
These methods use Q2, Q3, and Q4 data in addition to Q1 data. They extract the overall trend from more data points and apply Q1-specific seasonal adjustments. The advantage is more data for trend estimation. The disadvantage is added model complexity and assumptions about seasonal stability.

**Family C — Machine Learning (LightGBM):**
Included as an optional comparison point. Uses all quarters with engineered features. The disadvantage is severe: with ~30 training rows and 7 features, the model has only 4.3 rows per feature — far below the recommended minimum of 10–20.

---

### 2.2 Method 1: Seasonal Naive (Baseline)

**What it does:** The Q1 2027 forecast equals the Q1 2026 actual. Literally copies last year's same quarter with zero adjustment.

**Formula:** `Forecast(Q1 2027) = Actual(Q1 2026)`

**Example:** FOOTBALL Q1 2026 actual = 32,935 → Forecast Q1 2027 = 32,935.

**Why it exists:** This is the mandatory baseline that every other method must beat. The principle, established by Hyndman & Athanasopoulos in *Forecasting: Principles and Practice* (FPP3), is that any proposed model must demonstrate improvement over appropriate naive benchmarks. For seasonal data, the seasonal naive (same period last year) is the appropriate benchmark.

**When it works well:** When demand is stable year-to-year with no trend. If FOOTBALL sells roughly the same every Q1, this is hard to beat.

**When it fails:** When there's a consistent upward or downward trend. It will always be "one year late" in recognising growth or decline.

**Did it work?** Q1 WMAPE = **33.83%** (baseline). Q2 WMAPE = **19.40%** (baseline). All other methods are measured against these numbers.

**Family:** A (Same-Quarter)

---

### 2.3 Method 2: Seasonal Naive with Drift

**What it does:** Takes last year's Q1, then adds the average annual change — like drawing a straight line through all historical Q1 values and extending it forward.

**Formula:** `Drift = (Last Q1 − First Q1) / (number of years between them)`  
`Forecast(Q1 2027) = Q1 2026 + Drift × years_ahead`

**Example — FOOTBALL:**
- Q1 values: 50,162 (2023) → 42,017 (2024) → 37,231 (2025) → 32,935 (2026)
- Drift = (32,935 − 50,162) / 3 = −5,742 per year
- Forecast Q1 2027 = 32,935 + (−5,742) × 1 = 27,193

**Why it exists:** It captures linear trends that seasonal naive misses. If a category is consistently declining (like FOOTBALL and RUNNING), this method will extrapolate that decline. Hyndman & Athanasopoulos describe this as the "drift method" — the random walk equivalent with a constant growth rate.

**When it works well:** When there's a clear, steady upward or downward trend across multiple years.

**When it fails:** Badly. When trends reverse, it keeps extrapolating in the wrong direction. It also produces negative forecasts when the decline is steep enough — SANDAL Q2 was projected as 0 units (floored from a negative number). Demand cannot be negative.

**Did it work?** Q1 WMAPE = **39.74%** — worse than naive by 5.91pp. Q2 WMAPE = **23.60%** — worse than naive by 4.20pp. **Verdict: Destroyed value.** The trends in Al-Ikhsan's data are too noisy for linear extrapolation. Drift overreacts to recent declines and swings.

**Family:** A (Same-Quarter)

---

### 2.4 Method 3: Historical Average

**What it does:** Takes the simple arithmetic mean of all historical Q1 values.

**Formula:** `Forecast(Q1 2027) = mean(Q1 2023, Q1 2024, Q1 2025, Q1 2026)`

**Example — FOOTBALL:**
- Q1 values: 50,162 + 42,017 + 37,231 + 32,935 = 162,345
- Average = 162,345 / 4 = 40,586

**Why it exists:** Averaging is the simplest form of smoothing. By combining multiple years, it dilutes the impact of any single outlier year. The Q1 2025 anomaly (where TRAINING, SANDAL, KIDS, and LIFESTYLE all spiked +49% to +92%) gets averaged with the other 3 years rather than dominating the forecast.

**When it works well:** When demand is volatile and unpredictable from year to year (high coefficient of variation), but the long-run average is relatively stable. This is precisely the situation we found in Q1 data — categories swing wildly between years, but the 4-year average is a reasonable centre of gravity.

**When it fails:** When there's a strong, consistent trend. Averaging ignores whether demand is growing or shrinking — it treats a category trending upward the same as one trending downward. For Q2, where trend direction matters more, this limitation shows.

**Did it work?** Q1 WMAPE = **28.93%** — **best method for Q1, beating naive by +4.90pp (FVA = +14.5%)**. Q2 WMAPE = 22.29% — worse than naive by 2.89pp. This method is the Q1 winner specifically because Q1 has the highest year-to-year volatility among all quarters.

**Family:** A (Same-Quarter)

---

### 2.5 Method 4: YoY Growth with Damping (d=0.5, d=0.8, d=1.0)

**What it does:** Computes the geometric mean of historical year-over-year growth rates for Q1, then applies it to the most recent Q1 actual, with a damping factor that shrinks the growth rate toward zero.

**Formula:**  
`Growth rates: g₁ = Q1_2024/Q1_2023 − 1, g₂ = Q1_2025/Q1_2024 − 1, g₃ = Q1_2026/Q1_2025 − 1`  
`Geometric mean: ḡ = [(1+g₁)(1+g₂)(1+g₃)]^(1/3) − 1`  
`Forecast(Q1 2027) = Q1_2026 × (1 + ḡ × damping)^1`

**Why damping:** If TRAINING grew 92% from Q1 2024 to Q1 2025, should you expect another 92% growth? Almost certainly not — extreme growth rates tend to revert toward the mean over time. The damping factor (0.5, 0.8, or 1.0) shrinks the growth rate to express this skepticism. Damping=0.5 says "I believe only half the historical growth rate will persist." This concept originates from Gardner & McKenzie (1985), who proved that damped trends consistently outperform undamped trends in the M-competition forecasting series.

**Why three damping values:** We don't know the optimal damping level a priori, so we test three: conservative (0.5), moderate (0.8), and full (1.0, no damping). The backtest picks the best one.

**Growth rates were clipped to ±50%** to prevent runaway extrapolation from extreme swings (e.g., KIDS going from +133% to −57% in consecutive years).

**Did it work?**

| Variant | Q1 WMAPE | Q1 FVA | Q2 WMAPE | Q2 FVA |
|---------|----------|--------|----------|--------|
| d=0.5 | 35.84% | −2.01pp | 20.12% | −0.72pp |
| d=0.8 | 37.36% | −3.53pp | 20.55% | −1.15pp |
| d=1.0 | 39.19% | −5.36pp | 20.84% | −1.44pp |

**All three variants destroyed value on both Q1 and Q2.** More damping was better (d=0.5 was least bad), but even the most conservative setting couldn't beat naive. The reason: the YoY growth rates in this dataset are dominated by the Q1 2025 anomaly spike, which creates enormous variance in the growth rate estimates. The Q1-specific growth standard deviations range from 0.03 (FOOTBALL) to 0.96 (KIDS) — meaning KIDS' growth rate is essentially pure noise.

**Family:** A (Same-Quarter)

---

### 2.6 Method 5: STL Decomposition + Trend Extrapolation

**What it does:** Uses Seasonal and Trend decomposition using Loess (STL) to break the full 14-quarter series into three components: trend, seasonal pattern, and residual. Then extrapolates the trend forward using a linear fit on the last 8 trend points, and adds the Q1-specific seasonal factor.

**Formula:**  
`Time series = Trend + Seasonal + Residual`  
`Trend_Q1_2027 = linear_extrapolation(last 8 trend points)`  
`Seasonal_Q1 = average of Q1 seasonal components across all years`  
`Forecast = Trend_Q1_2027 + Seasonal_Q1`

**Why it exists:** STL uses ALL 14 quarters (not just Q1 data) to estimate the trend, giving it roughly 3.5× more data for trend estimation than same-quarter methods. The seasonal component captures Q1-specific patterns while the trend captures the overall direction. This is a standard approach described by Cleveland et al. (1990) — the original STL paper.

**When it works well:** When the seasonal pattern is stable across years and the trend is smooth. The normalized seasonal shape consistency test (Cell 5.5) checks whether Q1's share of annual demand is stable — if it is, STL can reliably separate trend from seasonality.

**When it fails:** When the series is too short. STL needs at least 2 full seasonal cycles (8 quarters) to decompose reliably. In the year=2024 backtest fold, only 5 quarters of history were available, causing STL to fail (return NaN). This gave STL only 12/18 valid test points.

**Did it work?** Q1 WMAPE = **43.30%** — worst of all methods, destroying 9.47pp of value vs naive. Q2 WMAPE = **23.80%** — also worst. STL's aggressive trend extrapolation overshot badly. With only 14 quarters, the trend component is unstable and sensitive to which quarters happen to appear at the end of the series.

**Family:** B (Full-Series)

---

### 2.7 Method 6: ETS (Damped Holt-Winters Exponential Smoothing)

**What it does:** Fits an Error-Trend-Seasonal state-space model to the full 14-quarter series. Simultaneously estimates three components: level (current baseline demand), trend (growth/decline rate), and seasonal factors (how much each quarter deviates from the trend). Uses additive trend and additive seasonal components, with damped trend to prevent overextrapolation.

**Formula (conceptual):**  
`Level(t) = α × [Y(t) − S(t−4)] + (1−α) × [Level(t−1) + φ×Trend(t−1)]`  
`Trend(t) = β × [Level(t) − Level(t−1)] + (1−β) × φ×Trend(t−1)`  
`Seasonal(t) = γ × [Y(t) − Level(t)] + (1−γ) × S(t−4)`  
`Forecast(t+h) = Level(t) + Σ(φⁱ × Trend(t)) + S(t+h−4)`

Where α, β, γ are smoothing parameters (estimated automatically by maximum likelihood), and φ is the damping parameter.

**Why it exists:** ETS is the classical textbook method for seasonal time series, recommended by Hyndman et al. (2008) in *Forecasting with Exponential Smoothing: The State Space Approach*. It's the default recommendation in FPP3 for series with fewer than 100 observations and clear seasonality. It uses ALL 14 quarters and adapts its weights automatically.

**When it works well:** When the seasonal pattern is well-established and the trend is gradual. ETS excels at short-to-medium term forecasting on single time series.

**When it fails:** With extreme volatility. ETS for TRAINING predicted 674 units for Q1 2027 — essentially zero — because TRAINING's steep decline (19,289 → 6,743, or −65%) caused the damped trend to extrapolate toward zero. The floor constraint prevented a literal zero, but 674 is still unrealistic (TRAINING will sell something). ETS also fails on the year=2024 backtest fold (insufficient history), giving it only 12/18 valid test points.

**Did it work?** Q1 WMAPE = **38.02%** — worse than naive by 4.19pp. Q2 WMAPE = **19.19%** — essentially tied with naive (+0.21pp FVA). ETS has the highest directional accuracy on Q1 (72.2%, tied with proportion_based), meaning it gets the up/down direction right even when the magnitude is off. But magnitude accuracy is what matters for ordering.

**Family:** B (Full-Series)

---

### 2.8 Method 7: Proportion-Based (Annual Forecast × Quarter Share)

**What it does:** A two-step approach:
1. Forecast total annual demand for 2027 by fitting a damped linear trend to historical annual totals (using all complete years)
2. Compute Q1's historical share of annual demand (e.g., "Q1 is typically 26% of annual FOOTBALL sales")
3. Multiply: `Q1 2027 = Annual_2027 × Q1_share`

**Formula:**  
`Annual_trend: slope from linear regression on [Annual_2023, Annual_2024, Annual_2025]`  
`Annual_2027 = Annual_2025 + slope × damping(0.8) × years_ahead`  
`Q1_share = mean(Q1_yr / Annual_yr) across complete years`  
`Forecast = Annual_2027 × Q1_share`

**Why it exists:** This method addresses a key limitation of same-quarter methods: with only 4 Q1 observations, growth rate estimates are noisy. By forecasting the annual total first (using 3 annual totals derived from all 12+ quarters), the trend estimate is more stable. The quarter share is a separate, relatively stable proportion. Combining them gives a Q1 forecast that benefits from more data without losing quarter-specificity.

This is a standard practice in retail demand planning, supported by Fildes & Petropoulos (2015): simple allocation rules are robust for retail planning.

**When it works well:** When the quarter's share of annual demand is consistent across years. The CV analysis (Cell 3.5) shows Q2 CV ranges from 0.04–0.44 — variable but mostly under 0.20 — while Q1 CV ranges from 0.18–0.42.

**When it fails:** When the quarter share shifts structurally (e.g., a new product launch that changes seasonal mix). Also fails on the year=2024 fold (needs ≥2 complete years for annual totals).

**Did it work?** Q1 WMAPE = **31.19%** — second best for Q1, beating naive by +2.64pp. **Q2 WMAPE = 10.01% — dominant winner for Q2, beating naive by +9.39pp (FVA = +48.4%).** The proportion method's Q2 performance is the standout result of this experiment. The 10pp gap between this method and the second-best (ETS at 19.19%) is enormous. It works because Q2's share of annual demand is relatively stable, and the annual trend is more predictable than quarter-specific trends.

**Family:** B (Full-Series)

---

### 2.9 Method 8 (Optional): LightGBM on Quarterly Data

**What it does:** Trains a gradient-boosted decision tree model on all 14 quarters × 6 categories with engineered features: same-quarter-last-year, same-quarter-2-years-ago, YoY growth rate, previous quarter's demand, rolling annual total, quarter number, and category encoding.

**Training details:** 30 training rows, 6 test rows, 7 features. Max depth = 3, num_leaves = 8, n_estimators = 50 — heavily constrained to prevent overfitting.

**Did it work?** On the single Q1 2026 holdout: WMAPE = **19.03%** — seemingly excellent. But this is a single test point (one quarter). The leave-one-year-out backtest (which evaluates across 3 folds) was not run for LGBM because the per-fold training sets would be too small (10–20 rows). With 4.3 rows per feature, overfitting risk is extreme. The model likely memorized patterns in 30 rows that won't generalize.

**Verdict:** Not recommended for production use. Included only as a comparison point to demonstrate that ML does not always beat simple methods — a finding consistent with the M4 forecasting competition (Makridakis et al., 2018).

**Family:** C (Machine Learning)

---

## 3. Results Summary

### 3.1 Full Model Comparison — Q1 Backtest

| Rank | Method | Family | WMAPE | MAE | Bias | Dir. Acc. | N_valid | FVA vs Naive | Status |
|------|--------|--------|-------|-----|------|-----------|---------|--------------|--------|
| **1** | **historical_avg** | **A** | **28.93%** | **6,971** | **+1,824** | **61.1%** | **18/18** | **+4.90pp** | **✓ SELECTED** |
| 2 | proportion_based | B | 31.19% | 7,654 | +567 | 75.0% | 12/18 | +2.64pp | ✓ Beats naive |
| 3 | seasonal_naive | A | 33.83% | 8,152 | +2,538 | 61.1% | 18/18 | Baseline | Baseline |
| 4 | yoy_growth_d05 | A | 35.84% | 8,637 | +2,630 | 50.0% | 18/18 | −2.01pp | ✗ Below naive |
| 5 | yoy_growth_d08 | A | 37.36% | 9,003 | +2,685 | 50.0% | 18/18 | −3.53pp | ✗ Below naive |
| 6 | ets_damped | B | 38.02% | 9,332 | +3,911 | 75.0% | 12/18 | −4.19pp | ✗ Below naive |
| 7 | yoy_growth_d10 | A | 39.19% | 9,444 | +2,722 | 50.0% | 18/18 | −5.36pp | ✗ Below naive |
| 8 | snaive_drift | A | 39.74% | 9,576 | +2,157 | 50.0% | 18/18 | −5.91pp | ✗ Below naive |
| 9 | stl_extrapolation | B | 43.30% | 10,626 | +6,155 | 50.0% | 12/18 | −9.47pp | ✗ Below naive |

**Only 2 of 9 methods beat Seasonal Naive on Q1.** The Q1 data is so volatile that most modelling approaches add noise rather than signal.

### 3.2 Full Model Comparison — Q2 Backtest

| Rank | Method | Family | WMAPE | MAE | Bias | Dir. Acc. | N_valid | FVA vs Naive | Status |
|------|--------|--------|-------|-----|------|-----------|---------|--------------|--------|
| **1** | **proportion_based** | **B** | **10.01%** | **2,415** | **+1,096** | **66.7%** | **6/12** | **+9.39pp** | **✓ SELECTED** |
| 2 | ets_damped | B | 19.19% | 4,630 | +3,793 | 50.0% | 6/12 | +0.21pp | Marginal |
| 3 | seasonal_naive | A | 19.40% | 4,659 | +1,120 | 50.0% | 12/12 | Baseline | Baseline |
| 4 | yoy_growth_d05 | A | 20.12% | 4,832 | +973 | 41.7% | 12/12 | −0.72pp | ✗ Below naive |
| 5 | yoy_growth_d08 | A | 20.55% | 4,936 | +886 | 41.7% | 12/12 | −1.15pp | ✗ Below naive |
| 6 | yoy_growth_d10 | A | 20.84% | 5,004 | +827 | 41.7% | 12/12 | −1.44pp | ✗ Below naive |
| 7 | historical_avg | A | 22.29% | 5,352 | +1,740 | 58.3% | 12/12 | −2.89pp | ✗ Below naive |
| 8 | snaive_drift | A | 23.60% | 5,668 | −105 | 41.7% | 12/12 | −4.20pp | ✗ Below naive |
| 9 | stl_extrapolation | B | 23.80% | 5,745 | +5,745 | 50.0% | 6/12 | −4.40pp | ✗ Below naive |

**Proportion-based dominates Q2 by nearly 10pp over the second-best method.** This is the clearest method selection signal in the entire experiment.

### 3.3 Per-Category Performance — Q1 (Best Method: historical_avg)

| Category | Q1 WMAPE | MAE | Bias | Dir. Accuracy | Assessment |
|----------|----------|-----|------|---------------|------------|
| FOOTBALL | 24.25% | 9,068 | +9,068 | 1/3 | Acceptable |
| LIFESTYLE | 24.84% | 10,555 | −4,581 | 1/3 | Acceptable |
| SANDAL | 31.43% | 7,486 | +2,268 | 3/3 | Moderate |
| RUNNING | 33.42% | 5,971 | +5,971 | 2/3 | Moderate |
| KIDS | 34.78% | 3,618 | −1,631 | 3/3 | Moderate |
| TRAINING | 40.65% | 5,129 | −153 | 1/3 | Poor |

### 3.4 Per-Category Performance — Q2 (Best Method: proportion_based)

| Category | Q2 WMAPE | MAE | Bias | Dir. Accuracy | Assessment |
|----------|----------|-----|------|---------------|------------|
| KIDS | 1.70% | 188 | −188 | 2/2 | Excellent |
| FOOTBALL | 2.17% | 2,130 | +2,130 | 0/2 | Excellent |
| LIFESTYLE | 2.63% | 2,044 | −2,044 | 1/2 | Excellent |
| RUNNING | 4.49% | 1,724 | −1,724 | 2/2 | Good |
| TRAINING | 13.23% | 3,419 | +3,419 | 0/2 | Good |
| SANDAL | 13.50% | 4,985 | +4,985 | 2/2 | Good |

### 3.5 Q1 2025 Anomaly Analysis

The anomaly investigation (Cell 3.6) identified a systematic spike across multiple categories in Q1 2025:

| Category | Q1 2025 vs Avg of Other Q1s | Flag |
|----------|----------------------------|------|
| TRAINING | +92.4% | ⚠️ ANOMALY |
| KIDS | +90.9% | ⚠️ ANOMALY |
| LIFESTYLE | +59.0% | ⚠️ ANOMALY |
| SANDAL | +49.2% | ⚠️ ANOMALY |
| FOOTBALL 2023 | +34.1% | ⚠️ ANOMALY (different year) |
| RUNNING 2026 | −38.1% | ⚠️ ANOMALY (decline, not spike) |

**Hypothesis:** The synchronised spike in Q1 2025 across 4 categories suggests a common external driver — most likely Raya timing, a major chain-wide promotion, or a clearance event. This event inflated Q1 2025 by 49–92% above the Q1 average, and Q1 2026 subsequently reverted to normal levels. This reversion was not a structural decline but a return to baseline.

**Impact on method selection:** This explains why YoY growth methods performed poorly — they computed growth rates that included the Q1 2025 spike-to-reversion swing, which is not representative of the true underlying trend. Historical average dilutes this anomaly across 4 years, making it the most robust Q1 method.

### 3.6 Confidence Interval Analysis

| Category | Q1 Forecast | Q1 90% CI | Q1 CI Width | Q2 Forecast | Q2 90% CI | Q2 CI Width |
|----------|-------------|-----------|-------------|-------------|-----------|-------------|
| FOOTBALL | 40,586 | 38,868 – 42,304 | ±4% | 37,120 | 33,616 – 40,624 | ±9% |
| RUNNING | 20,083 | 13,220 – 26,946 | ±34% | 12,205 | 9,369 – 15,041 | ±23% |
| SANDAL | 24,450 | 8,684 – 40,216 | ±64% | 14,534 | 6,334 – 22,734 | ±56% |
| KIDS | 9,935 | 1,017 – 18,853 | ±90% | 7,947 | 7,637 – 8,256 | ±4% |
| TRAINING | 12,342 | 0 – 24,752 | ±100% | 12,460 | 6,835 – 18,084 | ±45% |
| LIFESTYLE | 40,568 | 16,479 – 64,656 | ±59% | 48,173 | 44,810 – 51,535 | ±7% |

**Key observation:** Q1 CIs are dramatically wider than Q2 CIs for most categories. This reflects the Q1 2025 anomaly — the high variance in historical Q1 values inflates the standard deviation used for CI computation. FOOTBALL is the exception: its Q1 values follow a steady decline (50K → 42K → 37K → 33K) with low variance, producing a tight CI.

**Procurement recommendation:** For categories with CI width >50% (SANDAL, KIDS, TRAINING, LIFESTYLE on Q1), use the upper bound of the confidence interval for safety stock calculations. Under-ordering carries higher cost than over-ordering for most retail categories.

---

## 4. Final Forecast Output

### 4.1 Category-Level Forecast

| Category | Q1 2027 Forecast | Q1 Method | Q2 2027 Forecast | Q2 Method |
|----------|-----------------|-----------|-----------------|-----------|
| FOOTBALL | 40,586 | historical_avg | 37,120 | proportion_based |
| LIFESTYLE | 40,568 | historical_avg | 48,173 | proportion_based |
| SANDAL | 24,450 | historical_avg | 14,534 | proportion_based |
| RUNNING | 20,083 | historical_avg | 12,205 | proportion_based |
| TRAINING | 12,342 | historical_avg | 12,460 | proportion_based |
| KIDS | 9,935 | historical_avg | 7,947 | proportion_based |
| **TOTAL** | **147,964** | | **132,439** | |

### 4.2 Top-Down Disaggregation

Category forecasts were disaggregated to 193 active outlets using proportional allocation based on the last 4 complete quarters (Q2 2025 – Q1 2026). Total output: 2,280 rows (193 outlets × 6 categories × 2 quarters).

Validation: all 12 category × quarter combinations pass the sum check (outlet totals match category totals within ±15 units rounding error).

**Sample — Top 5 Outlets for FOOTBALL Q1 2027:**

| Outlet | Proportion | Q1 2027 Forecast |
|--------|-----------|-----------------|
| IOI | 3.33% | 1,351 |
| FRPE | 2.89% | 1,173 |
| AMJ | 2.75% | 1,116 |
| KTC | 2.07% | 838 |
| FRTC | 1.85% | 751 |

---

## 5. Known Limitations

1. **Extremely limited data:** Only 4 Q1 observations and 3 Q2 observations per category. Any statistical estimate derived from 3–4 points carries high uncertainty. The confidence intervals reflect this honestly.

2. **Q1 2025 anomaly is unexplained:** The synchronised spike across 4 categories has not been investigated with business stakeholders. If it was caused by a promotions that will repeat in Q1 2027, the historical average will understate demand.

3. **No Q2 2026 data:** Q2 2027 is a 2-year extrapolation from Q2 2025. The Q2 forecast will improve significantly once Q2 2026 actuals become available (~July 2026).

4. **Static outlet proportions:** The disaggregation uses historical proportions from the last 4 quarters. New outlets opened after Q1 2026, or outlets undergoing renovation, will have distorted proportions.

5. **No promotional calendar:** Major promotional events in Q1/Q2 2027 are not modelled. If procurement knows about planned promotions, they should manually adjust the forecast upward for affected categories.

6. **Backtest fold limitations:** STL, ETS, and proportion_based all fail on the year=2024 fold (insufficient history: only 5 quarters available, but these methods need ≥8 quarters or ≥2 complete years). This gives them only 12/18 valid test points for Q1 and 6/12 for Q2. Their WMAPE estimates are based on fewer observations than the simpler methods.

7. **ETS TRAINING issue:** ETS forecasts 674 units for TRAINING (both Q1 and Q2), which is unrealistically low. This is a known limitation of additive trend ETS on series with steep declines — the trend extrapolates toward zero. A floor constraint prevents literal zero but not unrealistically low values.

---

## 6. Improvement Roadmap

### Priority 1 — Immediate (<1 day)

**R1: Investigate Q1 2025 anomaly with business team** → Addresses: unexplained Q1 spike → What: Ask merchandising/marketing team what drove the Q1 2025 spike in TRAINING (+92%), KIDS (+91%), LIFESTYLE (+59%), SANDAL (+49%). Was it Raya timing? A clearance event? A chain-wide promotion? → Hypothesis: If it was a one-time event, the historical average is correct. If it's a repeating promotion, Q1 2027 may be understated by 20–40%. → Expected impact: Determines whether to adjust the Q1 forecast upward.

### Priority 2 — Data-Driven (3–5 days)

**R2: Re-run with Q2 2026 actuals when available** → Addresses: Q2 2027 is a 2-year extrapolation → What: When Q2 2026 actuals arrive (~July 2026), re-run the notebook. The proportion_based method will gain an additional data point for annual trend and the Q2 backtest will gain a third fold. → Expected impact: Q2 WMAPE improvement of 2–5pp from better annual trend estimate.

**R3: Add outlet-level low-volume flags** → Addresses: unreliable disaggregated forecasts for small outlets → What: Flag outlet-category pairs with <1% share as "use minimum order quantity rules." Their individual forecasts (<150 units/quarter) are noise. → Expected impact: Prevents procurement from placing unrealistically precise small orders.

### Priority 3 — Architectural (1–2 weeks)

**R4: Ensemble the Q1 methods** → Addresses: no single method dominates Q1 clearly → What: Combine historical_avg and proportion_based using a simple average or weighted combination (weights proportional to inverse WMAPE from backtest). This could smooth out the weaknesses of each individual method. → Hypothesis: Ensemble should score 28–30% WMAPE on Q1 — potentially 1–2pp better than historical_avg alone. → Expected impact: WMAPE −1–2pp on Q1.

**R5: Add Raya/CNY calendar features to proportion_based** → Addresses: event-driven Q1 variation → What: Instead of using a fixed Q1 share, compute event-adjusted shares (Q1 with Raya vs Q1 without Raya in the proportion calculation). → Expected impact: WMAPE −2–4pp on Q1 if events are the main source of Q1 volatility.

### Priority 4 — Advanced/Research

**R6: Bayesian structural time series (BSTS)** → Addresses: better uncertainty quantification → What: Replace the frequentist CI computation with a Bayesian model that produces proper posterior predictive intervals. Google's CausalImpact package uses BSTS internally and handles short series well. → Expected impact: Better-calibrated CIs; may not improve point forecast.

---

## 7. Next Steps (Action Table)

| # | Action | Owner | Priority | Est. Impact |
|---|--------|-------|----------|-------------|
| 1 | Investigate Q1 2025 anomaly with merchandising team | Jj + Business | P1 | Determines ±20–40% Q1 adjustment |
| 2 | Re-run notebook with Q2 2026 actuals (July 2026) | Jj | P2 | Q2 WMAPE −2–5pp |
| 3 | Add low-volume outlet flags to disaggregation output | Jj | P2 | Prevents bad small-outlet orders |
| 4 | Test ensemble of historical_avg + proportion_based on Q1 | Jj | P3 | Q1 WMAPE −1–2pp |
| 5 | Present forecast to CTO/CFO with CI bands and caveats | Jj + Supervisor | P1 | Stakeholder alignment |
| 6 | Document as EXP-008 in experiment changelog | Jj | P1 | Audit trail |

---

## 8. Conclusion

EXP-008 establishes the first production-ready quarterly forecasting pipeline for Al-Ikhsan Sports. Across 9 tested methods, **historical_avg wins Q1 2027 (WMAPE 28.93%, FVA +4.90pp)** and **proportion_based wins Q2 2027 (WMAPE 10.01%, FVA +9.39pp)**. Only 2 of 9 methods beat the seasonal naive baseline on Q1, and only 2 beat it on Q2 — confirming that with 14 quarters of data, simple methods outperform complex ones, consistent with findings from the M4 forecasting competition.

The most important finding beyond the method selection is the **Q1 2025 anomaly**: four categories spiked +49% to +92% above their Q1 average, then reverted in Q1 2026. This explains why growth-rate methods (YoY, Drift) fail — they mistake a one-time spike-to-reversion for a structural trend. Understanding the business cause of this spike (Raya timing? chain-wide promotion?) is the single most valuable next step for improving the Q1 forecast.

The pipeline produces forecasts at Category level and disaggregates to 193 outlets × 6 categories × 2 quarters = 2,280 procurement-ready order quantities. All disaggregation totals validate against category forecasts within ±15 units. The notebook is self-contained, reproducible, and should be re-run when Q2 2026 actuals become available.

Full results are logged in EXPERIMENT_CHANGELOG.md.

---

## References

| Reference | Key Contribution to This Experiment |
|-----------|-------------------------------------|
| Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (FPP3) | Seasonal naive baseline requirement; ETS methodology; STL decomposition |
| Gardner & McKenzie (1985), "Forecasting Trends in Time Series" | Damped trend principle — damped methods beat undamped in M-competitions |
| Cleveland et al. (1990), "STL: A Seasonal-Trend Decomposition Procedure Based on Loess" | STL methodology |
| Hyndman et al. (2008), *Forecasting with Exponential Smoothing* | ETS state-space framework |
| Makridakis et al. (2018), M4 Competition | Simple methods competitive with ML on short individual series |
| Gilliland (2010), *The Business Forecasting Deal* | FVA framework — every step must prove it adds value |
| Fildes & Petropoulos (2015) | Proportion-based allocation rules for retail planning |
| Gross & Sohl (1990); Hyndman et al. (2011) | Top-down disaggregation outperforms bottom-up when lower-level data is noisy |
| Bergmeir, Hyndman & Koo (2018) | Leave-one-out CV validity for stationary/trend-stationary series |
