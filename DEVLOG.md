# Development Log

> **Project:** Al-Ikhsan Demand Forecasting  
> **Timeline:** Mar 25 – Apr 25, 2026  
> **Owner:** Tan Jun Jie 

## Guideline Architecture
* Aggregation layer: weekly by three dimensions, product subcategory, gender, and price band (e.g. <MYR200, MYR200–500, MYR500+), add in outlet category (Store A,B,C, FS, etc) for additional layer to test later. 
* Add the sell-through rate as a feature. Compute sell-through per SKU per week as units sold / available stock per day × 7. Adapt the calculation for the SKU level (for the computation layer) and the aggregation level (for the training layer). 

* Model choice for the POC. With 2–3 years of weekly data at the aggregation level, you have perhaps 50–150 weeks per series — enough for gradient boosting (LightGBM or XGBoost) with lag features, but not enough for deep sequence models like N-BEATS or Temporal Fusion Transformer
*  Feature engineering: Lag features: sales at t-1, t-2, t-4, t-8, t-13, t-26 (captures last week, fortnight, month, quarter, and prior-year-same-period), Rolling statistics: 4-week and 13-week rolling mean and standard deviation, Sell-through rate lags (same windows), Calendar features: week-of-year, month, quarter, is_CNY_week, is_Raya_week, is_sale_event
* **Recursive forecasting to 26 weeks** You cannot use a direct multi-step model without either heavy multi-output engineering or significant accuracy degradation at long horizons. The practical approach for the POC is recursive (also called iterated one-step-ahead): the model predicts week t+1, that prediction becomes an input lag for predicting t+2, and so on. The critical implementation detail is that each recursive step must update all lag and rolling features using the growing predicted series. Accuracy degrades across the horizon — this is expected and should be communicated to the client. Confidence intervals widen accordingly.
* Validation strategy. Use walk-forward cross-validation: train on Q1/Q2 of year 1, validate on Q1/Q2 of year 2 (or year 2 train, year 3 validate if you have three years). Report MAPE at the aggregation level, not the SKU level, since that is the level at which the model is trained.
*  Since new SKUs launch every year and have no sales history, you cannot forecast them directly. Instead, you use the fact that every new SKU belongs to a known aggregation group (subcategory × gender × price band). The group-level forecast from trained model gives you the total volume for that bucket. This part then distributes that total across individual SKUs using historical contribution ratios derived from analogous past SKUs.
* Mapping methodology. For each new Q1/Q2 SKU, find its most similar historical SKU(s) using a matching rule based on: subcategory (exact match required), gender (exact match required), price band (exact or adjacent match), and optionally product-level attributes if available (e.g. material, silhouette, collection tier). This is a rule-based lookup for the POC — no ML needed at this stage. A new SKU may map to one historical analogue (clean) or to a weighted blend of several (more robust when there are limited analogues).
* Computing the ratio. For each matched historical SKU, compute its contribution ratio within its aggregation group during the equivalent historical Q1/Q2 period: ratio_sku = sku_sales / group_total_sales. Average this ratio across matched analogues and any available years. The ratio is what you apply to the trained model forecast to allocate volume to the new SKU.
* Handling edge cases. Some groups will have many new SKUs with no clean historical match — flag these explicitly rather than silently distributing volume. In the POC, a simple fallback is equal-weight distribution within the group (assume all new SKUs in the same bucket are equally likely to sell). Document which SKUs used mapping ratios versus equal-weight fallback, as this gives the client a clear picture of forecast confidence per SKU.
* The forecast gives you expected unit sales. The purchase order requires you to work backward to required order quantity. BAsed on the MOH, calculate the order needed for a specific SKU.


---

## Week 0 (Mar 20 & Mar 24) — Pre-kick Off

### Mar 20 (Fri)


- Create a [modularization ML pipeline](src) 
- [✅] Set up logging infrastructure: MLflow tracker, experiment changelog, devlog, operation log. 
- [✅] Initial pipeline run with baseline + gradient boosting model
- [✅] Understand the existing data source
- [✅] Perform first version of [data exploration](notebooks\data_exploration.ipynb) and [feature exploration](notebooks\feature_exporation.ipynb) 
- [ ] Handle the stock out scenario 
    - Stock out ( 0 number of stock) not representing the demand is 0
    - This information needs to be flag out to show that the sale is 0 due to insufficient of number of stock



### Mar 24 (Tues)
- [ ] Explore on the marketing calender dataset 
- [ ] Converting the unstructure raw data into feature 
- [ ] Document selection documentation


---
## Week 1 (MAC 25 – MAC 31)

### Mar 29 (Sun)
- [ ] Complete [interactive pipeline notebook](notebooks\training_pipeline_interactive.ipynb) 
- [ ] Ran first experiment with weekly x category aggregation level. View Result in [here](report\result_exp_001.md)
### Mar 30 (Mon)
- [ ] Remove the categories that is not performing with enough entries. Only keep the categories ( `FOOTBALL,LIFESTYLE,RUNNING, SANDAL, TRAINING, KIDS` ) ** Remark ** For the `Basketball` and `Outdoor` can revise back when doing with more wider granularity (exp: Monthly) 
- [ ] Consider to perform `FOOTBALL,LIFESTYLE,RUNNING, SANDAL, TRAINING, KIDS` with lightGBM while `Basketball` and `Outdoor` can use rule-based method, such as Naive
-  [ ] Perform further studies on my basketball is not performing. It should be performing well as the number is quite make sense. 
- [ ] Fix `bug_001`
- [ ] Fix `bug_002`
### Mar 31 (Tues)
- [ ] Added [external calender generating file](src\data\build_external_calendar.py) and [external calender getter file](src\data\build_marketing_features_weekly.py)
- [ ] Perform extra feature exploration on the additional [external calender information](notebooks\stage2b_external_features_study.ipynb)
- [ ] `ramadan_week_num` (upgraded from `is_ramadan`), `is_cny` , `is_national_sale`, `is_northeast_monsoon`, `is_epl_season`, `is_school_holiday`, `is_school_reopen_pre2w`, is newly added into pipeline to be tested with the model
- [ ] [`experiment_002`](report\result_exp_002.md) was the second round of experimenting
- [ ] Performing task for getting the order number form the forecasting value through ```Order = Forecasting Value - Incoming Stock - Close Stock on hand```



---

## Week 2 (Apr 01 – Apr 08)

### Apr 1 (Wed)
- [ ] Created the [jupyter file](notebooks\monthly_order_calculation.ipynb) to calculate the pipeline of the order number
- [ ] Found out that  `GTI` is not suitable to be used for computing the incoming stock unless it is calculating the order based on outlet level
- [ ] Now is simply assuming the incoming stock by getting the sum of number for po with the same month in `rec date` as the incoming stock for that particular month
- [ ] The stock in hand is simply summing the close stock data for each month

### Apr 2 (Thurs)
- [ ] Perform subcategory and outlet level forecasting
- [ ] Perform experiment to see how different aggregation level can affect the output of the matrics. See experiment [`Exp 003`](report\result_exp_003.md)
- [ ] Study the relationship between different threshold level on the minimum weeks. See [`Exp 004`](report\result_exp_004.md)

### Apr 3 (Fri)
- [ ] Try Optuna to improve the performance for Outlet x Category Level in LightBoosting
- [ ] Add google trend and any other information ( social media into training )

### Apr 6 (Mon)
- [ ] Try with random forest model to see the output of the model
- [ ] Try with reomove the combination that is low in FVA

### Apr 7 (Tues)
- [ ] Try with remove the outlet that is low in WMAPE and only focus on the outlet that can bring positive result
- [ ] Study on the correct matrics that can be used to analyse the performance of the model


## Week 3 (Mar 10 – Mar 14)

---

## Week 4 (Mar 17 – Mar 21)

---


---

## Bugs & Issues Log

> Track bugs here so you don't lose them. Move to the daily section once resolved.

| Code | Date Found | Description | Status | Date Fixed | Fix Summary |
|---|-----------|-------------|--------|-----------|-------------|
| `bug_001` | _Mar 30_ | _The week started in Tuesday instead of Monday which cause the `is_ramadan` and `is_cny` to be 0 in all entries as the flagging logic is detecting the Monday to flag it as special festival_ | FIXED | _Mar 30_ | _Change [data Loader](src\data\data_loader.py) line 95 from `to_period("W-MON")` to `dt.to_period("W-SUN")`_ |
| `bug_002` | _Mar 30_ | _`is_cny` flag always 0 — the `holidays` library returns Malay locale names ("Tahun Baharu Cina") but keyword list only had "tahun baru cina" (missing "h" in baharu). Also, Raya matched none because library uses "Eid al-Fitr" not Malay keywords._ | FIXED | _Mar 30_ | _Added `"eid al-fitr"` to Raya keywords and `"tahun baharu cina"` to CNY keywords in both [feature_engineering.py](src/features/feature_engineering.py) `_add_holiday_features()` and the notebook cell. Also added `"islamic" not in nl` guard to prevent "Islamic New Year" matching CNY._ |
| `bug_003` | _Apr 03_ | _The forecastable logic is not appliable for multiple category aggregation level. It fails when facing multiple category and will create duplicated entires_ | FIXED / PENDING | _Apr 03_ | _change from `forecastable = week_counts[week_counts >= min_weeks].index.tolist()`to`filtered = weekly_sku_ts.merge(forecastable_df, on=group_col, how="inner").copy()`_ |
| _ | __ | __ | FIXED / PENDING | __ | __ |
---

## Key Decisions

> One-liner decisions that affect the whole project. Reference experiment changelog for details.

| Date | Decision | Rationale |
|------|----------|-----------|
| _e.g. Feb 26_ | _Use weekly aggregation, not daily_ | _Too sparse at daily level for most SKUs_ |
| _e.g. Mar 05_ | _Filter SKUs with < 20 weeks data_ | _Not enough signal for meaningful forecast_ |
  - [ ] **Sat Apr 04 | MODEL TRAINING:** MAPE=83.23%, MAE=4.13, RMSE=7.01 — best=lightgbm_v1, FVA(WMAPE)=+5.7%, categories=1176 `[RUN-20260404-101451]` _(review & expand)_
  - [ ] **Tue Apr 07 | MODEL TRAINING:** MAPE=76.05%, MAE=4.10, RMSE=7.02 — best=lightgbm_v1, FVA(WMAPE)=+6.5%, categories=1176 `[RUN-20260405-014400]` _(review & expand)_
