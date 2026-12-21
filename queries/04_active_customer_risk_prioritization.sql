-- ============================================================================
-- Query 04: Active Retained Customer Risk Prioritization (CRM Retention Queue)
-- Engine: DuckDB / ANSI SQL (Strictly Read-Only)
-- Purpose: Rank currently active (retained) subscribers by expected annual
--          revenue loss (ARR * predicted_churn_prob) using NTILE & DENSE_RANK
--          so CRM/Retention teams target highest-ROI accounts first.
-- ============================================================================

WITH active_scored AS (
    SELECT
        customer_id,
        contract_type,
        internet_service,
        payment_method,
        tenure_cohort,
        tenure_months,
        security_support_bundle,
        monthly_charges,
        annual_revenue_run_rate,
        predicted_churn_prob,
        risk_tier,
        ROUND(monthly_charges * predicted_churn_prob, 2)            AS expected_mrr_loss_usd,
        ROUND(annual_revenue_run_rate * predicted_churn_prob, 2)    AS expected_arr_loss_usd
    FROM read_csv_auto('analysis/telco_churn_bi_ready.csv')
    WHERE churn_flag = 0
),

risk_deciles AS (
    SELECT
        *,
        NTILE(10) OVER (ORDER BY predicted_churn_prob DESC)         AS risk_decile,
        DENSE_RANK() OVER (
            PARTITION BY risk_tier
            ORDER BY expected_arr_loss_usd DESC
        )                                                           AS tier_priority_rank
    FROM active_scored
)

SELECT
    risk_tier,
    COUNT(*)                                                        AS active_customers,
    ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2)   AS share_of_active_pct,
    ROUND(AVG(predicted_churn_prob) * 100.0, 2)                     AS avg_churn_prob_pct,
    ROUND(SUM(monthly_charges), 2)                                  AS gross_mrr_exposure_usd,
    ROUND(SUM(annual_revenue_run_rate), 2)                          AS gross_arr_exposure_usd,
    ROUND(SUM(expected_mrr_loss_usd), 2)                            AS expected_mrr_loss_usd,
    ROUND(SUM(expected_arr_loss_usd), 2)                            AS expected_arr_loss_usd,
    ROUND(SUM(expected_arr_loss_usd) * 0.20, 2)                     AS base_case_20pct_save_arr_usd
FROM risk_deciles
GROUP BY risk_tier
ORDER BY expected_arr_loss_usd DESC;
