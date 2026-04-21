# Order Quantity Calculation Plan

> **Project**: Al-Ikhsan Sports — Category-Level Order Quantity Calculation  
> **Date**: 31 March 2026  
> **Formula**: `Order = Forecasted Demand − On-Hand Stock − Incoming Stock`

---

## Formula Components & Data Source Mapping

| Formula Component | Data Source | Table | Key Column | Granularity |
|---|---|---|---|---|
| **Forecasted Demand** | Model output | `output/predicted_demand_holdout.csv` | `predicted_order_qty` | Weekly × Category |
| **On-Hand Stock** | CS (Current Stock) snapshot | `dataset/v2/POC_AI_CS_ANALYSIS.csv` | `CS Qty` | Monthly × Outlet × SKU |
| **Incoming Stock** | Receiving records | `dataset/v2/POC_AI_RECEIVING_ANALYSIS.csv` | `Rcv Qty` | Daily × Outlet × SKU × PO |
| **SKU → Category mapping** | SKU Master | `dataset/v2/POC_AI_SKUERP_MASTER.csv` | `Category` | Static |

---

## Step-by-Step Calculation for Category X, Month M

### Step 1 — Aggregate Forecasted Demand to Monthly

Predictions are weekly. Sum them to monthly:

```
Monthly_Demand(Category, Month) = SUM(predicted_order_qty)
    WHERE Category = X
    AND Week Start falls within Month M
```

**Example — FOOTBALL, Nov 2025:**  
`3,325 + 2,951 + 2,537 + 3,204 = 12,017 units`

### Step 2 — Get On-Hand Stock (from CS Snapshot)

CS snapshots are month-end, at Outlet × SKU grain. Aggregate to category level:

```
On_Hand(Category, Month) = SUM(CS Qty)
    WHERE CS Date = latest snapshot before forecast month
    JOIN SKUERP_MASTER ON Skuerp → filter by Category = X
```

**Reference — On-Hand Stock by Category (from data):**

| Category | Oct 2025 | Nov 2025 | Dec 2025 | Jan 2026 |
|---|---|---|---|---|
| FOOTBALL | 106,120 | 96,799 | 94,796 | 88,049 |
| LIFESTYLE | 101,498 | 93,924 | 80,421 | 64,986 |
| RUNNING | 38,098 | 35,517 | 34,322 | 33,361 |
| SANDAL | 33,730 | 30,771 | 27,748 | 26,280 |
| TRAINING | 29,755 | 26,671 | 23,249 | 19,989 |
| KIDS | 20,018 | 18,236 | 16,254 | 15,140 |

### Step 3 — Get Incoming Stock (POs In-Transit)

From `RECEIVING_ANALYSIS`, identify POs that are **created but not yet fully received** as of the calculation date:

```
Incoming(Category, Month) = SUM(Rcv Qty)
    WHERE PO Create Date <= today
    AND Rcv Date falls within the forecast month (expected arrival)
    JOIN SKUERP_MASTER ON Skuerp → filter by Category = X
```

**Reference — Received Qty by Category:**

| Category | Nov 2025 | Dec 2025 | Jan 2026 |
|---|---|---|---|
| FOOTBALL | 574 | 8,710 | 6,107 |
| LIFESTYLE | 0 | 974 | 2,009 |
| RUNNING | 0 | 3,243 | 6,557 |
| SANDAL | 0 | 564 | 2,835 |
| TRAINING | 0 | 0 | 0 |
| KIDS | 0 | 0 | 1,100 |

**Caveat**: Current RECEIVING data only records **already-received** POs (historical). For a true production system, an **open PO report** (POs created but not yet received) is needed. The median lead time is ~20 days (P75 = 59 days).

### Step 4 — Compute Net Order

```
Order_Qty(Category, Month) = MAX(0, Monthly_Demand − On_Hand − Incoming)
```

`MAX(0, ...)` prevents negative orders (no "return" via this formula).

---

## Worked Example: FOOTBALL, November 2025

| Component | Value | Source |
|---|---|---|
| Forecasted Demand | 12,017 | Sum of weekly predictions (Nov weeks) |
| On-Hand Stock | 106,120 | CS snapshot Oct 31, 2025 |
| Incoming Stock | 574 | Receiving in Nov 2025 |
| **Net Order** | **MAX(0, 12,017 − 106,120 − 574) = 0** | No order needed — sufficient stock |

---

## Key Considerations

### 1. Sellable Stock Ratio

On-hand stock is chain-wide across all ~230 outlets — not all stock is sellable everywhere (could be stuck in wrong outlets). Consider applying a **sellable stock ratio**:

```
Effective_On_Hand = On_Hand × Sellable_Ratio
```

Where `Sellable_Ratio` is typically 60–80% depending on the category and distribution efficiency.

### 2. Safety Stock Buffer

Include a safety buffer to account for forecast error and demand variability:

```
Safety_Stock = z × σ_forecast × √(Lead_Time_weeks)
```

Where:
- `z` = service level factor (e.g., z = 1.65 for 95% service level, z = 2.33 for 99%)
- `σ_forecast` = standard deviation of forecast error (from model evaluation)
- `Lead_Time_weeks` = average replenishment lead time in weeks

### 3. Lead Time Coverage

With median lead time of 20 days (up to 59 days at P75), the order must cover demand for `current month + lead time period`, not just the order month:

```
Demand_to_Cover = Demand(Month M) + Demand(Lead_Time_remaining)
```

### 4. CS Data Granularity

CS snapshots are **monthly** (month-end). In production, daily stock feeds would make the calculation more precise. Currently, the calculation is limited to month-end granularity.

### 5. GTI/GTO (Inter-Store Transfers)

GTI (Goods Transfer In) and GTO (Goods Transfer Out) **redistribute existing stock** between outlets but don't add new inventory to the chain. They are:
- **Irrelevant** for the purchasing/order calculation (chain-wide total doesn't change)
- **Critical** for allocation decisions (which outlet gets what portion of the order)

### 6. Lead Time Statistics (from data)

| Percentile | Lead Time (days) |
|---|---|
| P10 | 10 |
| P25 | 14 |
| P50 (median) | 20 |
| P75 | 59 |
| P90 | 111 |
| P95 | 169 |

---

## Recommended Production Formula (Enhanced)

```
Order_Qty = MAX(0,
    Forecasted_Demand_over_(Lead_Time + Review_Period)
    + Safety_Stock
    − On_Hand_Stock × Sellable_Ratio
    − In_Transit_Stock
)
```

This is the standard **Order-Up-To (OUT) model** used in retail inventory management, where the ML forecast plugs directly into the demand component.

---

## Data Pipeline Summary

```
SKUERP_MASTER (Category mapping)
        │
        ├──→ CS_ANALYSIS ──→ On-Hand Stock (by Category, monthly)
        │
        ├──→ RECEIVING_ANALYSIS ──→ Incoming Stock (by Category, monthly)
        │
        └──→ predicted_demand_holdout.csv ──→ Forecasted Demand (by Category, weekly → monthly)
                                                      │
                                                      ▼
                                    Order_Qty = MAX(0, Demand − OnHand − Incoming)
```
