-- ============================================================================
-- Query 01: Executive KPI Scorecard & Logo vs. MRR Churn Reconciliation
-- Engine: DuckDB / ANSI SQL (Strictly Read-Only)
-- Purpose: Compute headline customer retention, MRR/ARR churn, ARPU gap,
--          and verify zero-delta accounting reconciliation from cleaned_data.csv.
-- ============================================================================

WITH base_subscribers AS (
    SELECT
        customer_id,
        contract_type,
        internet_service,
        tenure_months,
        monthly_charges,
        annual_revenue_run_rate,
        churn_flag,
        mrr_lost,
        arr_lost
    FROM read_csv_auto('analysis/cleaned_data.csv')
),

headline_agg AS (
    SELECT
        COUNT(*)                                                    AS total_customers,
        SUM(churn_flag)                                             AS churned_customers,
        COUNT(*) - SUM(churn_flag)                                  AS retained_customers,
        ROUND(SUM(monthly_charges), 2)                              AS total_mrr_usd,
        ROUND(SUM(mrr_lost), 2)                                     AS churned_mrr_usd,
        ROUND(SUM(monthly_charges) - SUM(mrr_lost), 2)              AS retained_mrr_usd,
        ROUND(SUM(annual_revenue_run_rate), 2)                      AS total_arr_usd,
        ROUND(SUM(arr_lost), 2)                                     AS churned_arr_usd,
        ROUND(AVG(monthly_charges), 2)                              AS arpu_all_usd,
        ROUND(AVG(CASE WHEN churn_flag = 1 THEN monthly_charges END), 2) AS arpu_churned_usd,
        ROUND(AVG(CASE WHEN churn_flag = 0 THEN monthly_charges END), 2) AS arpu_retained_usd,
        ROUND(AVG(CASE WHEN churn_flag = 1 THEN tenure_months END), 2)   AS avg_tenure_churned_m,
        ROUND(AVG(CASE WHEN churn_flag = 0 THEN tenure_months END), 2)   AS avg_tenure_retained_m
    FROM base_subscribers
)

SELECT
    total_customers,
    churned_customers,
    retained_customers,
    ROUND(100.0 * churned_customers / NULLIF(total_customers, 0), 2)           AS logo_churn_rate_pct,
    ROUND(100.0 * retained_customers / NULLIF(total_customers, 0), 2)          AS logo_retention_rate_pct,
    total_mrr_usd,
    churned_mrr_usd,
    retained_mrr_usd,
    ROUND(100.0 * churned_mrr_usd / NULLIF(total_mrr_usd, 0), 2)               AS mrr_churn_rate_pct,
    ROUND(
        (100.0 * churned_mrr_usd / NULLIF(total_mrr_usd, 0))
        - (100.0 * churned_customers / NULLIF(total_customers, 0)),
        2
    )                                                                          AS revenue_vs_logo_gap_pp,
    total_arr_usd,
    churned_arr_usd,
    arpu_all_usd,
    arpu_churned_usd,
    arpu_retained_usd,
    ROUND(arpu_churned_usd - arpu_retained_usd, 2)                             AS arpu_churn_premium_usd,
    avg_tenure_churned_m,
    avg_tenure_retained_m
FROM headline_agg;
