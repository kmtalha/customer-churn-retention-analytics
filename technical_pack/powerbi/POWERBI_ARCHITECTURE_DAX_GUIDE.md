# Power BI Architecture, Portable Power Query (M), Production DAX & Mobile Layout Guide

## 1. Star Schema Blueprint
The Power BI Desktop Project (`analysis/powerbi/TelcoRetain_Churn_Analytics.pbip`) ships with a clean tabular model (`FactTelcoChurn`) ready for zero-friction opening, and scales cleanly into an enterprise Star Schema when connected to a live telecom warehouse:

- **Fact Table (`FactTelcoChurn`):** Grain = 1 row per `customer_id` (`7,043` accounts), holding additive monetary facts (`monthly_charges`, `annual_revenue_run_rate`, `mrr_lost`, `arr_lost`, `active_at_risk_mrr`, `active_at_risk_arr`), status flags (`churn_flag`, `is_autopay`), and ML score (`predicted_churn_prob`).
- **Recommended Warehouse Dimensions (1-to-Many, Single-Direction Filters):**
  - `DimCustomer` (`customer_id`, `gender`, `senior_segment`, `partner`, `dependents`)
  - `DimContract` (`contract_type`, `paperless_billing`, `payment_method`, `is_autopay`)
  - `DimServicePlan` (`internet_service`, `security_support_bundle`, `addon_count`, `monthly_charge_tier`)
  - `DimTenureCohort` (`tenure_cohort`, `tenure_cohort_order`, `matured_6m_flag`, `matured_12m_flag`) — sort `tenure_cohort` by `tenure_cohort_order`.
  - `DimRiskTier` (`risk_tier` — High Risk / Medium Risk / Low Risk).

---

## 2. Portable Power Query (M) — Zero Hardcoded Local Paths
All data ingestion uses the `DataFolderPath` Power Query parameter (`expressions.tmdl`) instead of personal drive paths:

```powerquery
let
    Source = Csv.Document(
        File.Contents(DataFolderPath & "\telco_churn_bi_ready.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.None]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"tenure_months", Int64.Type},
            {"tenure_cohort_order", Int64.Type},
            {"monthly_charges", type number},
            {"total_charges", type number},
            {"annual_revenue_run_rate", type number},
            {"churn_flag", Int64.Type},
            {"mrr_lost", type number},
            {"arr_lost", type number},
            {"predicted_churn_prob", type number},
            {"active_at_risk_mrr", type number},
            {"active_at_risk_arr", type number}
        }
    )
in
    Typed
```

---

## 3. Production DAX Measures (`DIVIDE` & `VAR ... RETURN`)

```dax
Total MRR ($) =
SUM ( FactTelcoChurn[monthly_charges] )

Churned MRR ($) =
SUM ( FactTelcoChurn[mrr_lost] )

Churned ARR ($) =
SUM ( FactTelcoChurn[arr_lost] )

Logo Churn Rate =
VAR ChurnedCount = SUM ( FactTelcoChurn[churn_flag] )
VAR TotalCount = COUNTROWS ( FactTelcoChurn )
RETURN
    DIVIDE ( ChurnedCount, TotalCount, 0 )

MRR Churn Rate =
VAR LostMRR = [Churned MRR ($)]
VAR PortfolioMRR = [Total MRR ($)]
RETURN
    DIVIDE ( LostMRR, PortfolioMRR, 0 )

Revenue vs Logo Churn Gap (pp) =
([MRR Churn Rate] - [Logo Churn Rate]) * 100

Active High-Risk ARR ($) =
SUM ( FactTelcoChurn[active_at_risk_arr] )

Expected High-Risk ARR Loss ($) =
SUMX (
    FILTER (
        FactTelcoChurn,
        FactTelcoChurn[churn_flag] = 0
            && FactTelcoChurn[risk_tier] = "High Risk"
    ),
    FactTelcoChurn[annual_revenue_run_rate] * FactTelcoChurn[predicted_churn_prob]
)

Base Case Retention ROI (20% Save) =
[Expected High-Risk ARR Loss ($)] * 0.20
```

---

## 4. Mobile Layout Guide (Power BI Mobile App)
1. **Top KPI Stack (3 single-column cards):** `MRR Churn Rate`, `Churned ARR ($)`, and `Active High-Risk ARR ($)`.
2. **Primary Insight Visual:** `Churned MRR ($) & Logo Churn Rate by Tenure Cohort` (full width, clean data labels).
3. **Action Visual:** `Active High-Risk ARR ($) by Contract Type` bar chart with `Contract Type` horizontal pill slicer pinned directly below KPIs.
4. Avoid multi-column matrices on narrow phone viewports; reserve the `Tenure Cohort Scorecard` and `ML Risk Tier Scorecard` matrices for Desktop/Tablet layouts.
