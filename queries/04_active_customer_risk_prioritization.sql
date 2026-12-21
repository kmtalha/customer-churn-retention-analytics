-- ============================================================================
-- Query 04: Active Customer CRM Risk Prioritization Queue (Top-25 per Tier)
-- Engine: DuckDB / ANSI SQL (Strictly Read-Only, 4-Table Star-Schema JOIN)
-- Tables: fact_billing INNER JOIN fact_ml_risk_scores INNER JOIN dim_subscriptions
--         INNER JOIN dim_customers
-- Purpose: Score currently active (retained) subscribers using NTILE(10) risk
--          deciles and DENSE_RANK() per intervention tier so CRM teams receive
--          a directly executable outreach queue (zero discarded CTE columns).
-- ============================================================================

WITH active_scored AS (
    SELECT
        b.customer_id,
        c.senior_segment,
        s.contract_type,
        s.internet_service,
        s.security_support_bundle,
        b.payment_method,
        b.tenure_cohort,
        b.tenure_months,
        b.monthly_charges,
        b.annual_revenue_run_rate,
        r.calibrated_churn_prob,
        r.intervention_tier,
        ROUND(b.monthly_charges * r.calibrated_churn_prob, 2)         AS expected_mrr_loss_usd,
        ROUND(b.annual_revenue_run_rate * r.calibrated_churn_prob, 2) AS expected_arr_loss_usd
    FROM read_csv_auto('data/warehouse/fact_billing.csv') AS b
    INNER JOIN read_csv_auto('data/warehouse/fact_ml_risk_scores.csv') AS r
        ON b.customer_id = r.customer_id
    INNER JOIN read_csv_auto('data/warehouse/dim_subscriptions.csv') AS s
        ON b.customer_id = s.customer_id
    INNER JOIN read_csv_auto('data/warehouse/dim_customers.csv') AS c
        ON b.customer_id = c.customer_id
    WHERE b.churn_flag = 0
),

prioritized_queue AS (
    SELECT
        customer_id,
        intervention_tier,
        NTILE(10) OVER (ORDER BY calibrated_churn_prob DESC)          AS risk_decile,
        DENSE_RANK() OVER (
            PARTITION BY intervention_tier
            ORDER BY expected_arr_loss_usd DESC, customer_id ASC
        )                                                             AS tier_priority_rank,
        contract_type,
        internet_service,
        security_support_bundle,
        payment_method,
        senior_segment,
        tenure_cohort,
        tenure_months,
        monthly_charges,
        annual_revenue_run_rate,
        ROUND(calibrated_churn_prob * 100.0, 2)                       AS calibrated_churn_prob_pct,
        expected_mrr_loss_usd,
        expected_arr_loss_usd
    FROM active_scored
)

SELECT
    intervention_tier,
    tier_priority_rank,
    risk_decile,
    customer_id,
    contract_type,
    internet_service,
    security_support_bundle,
    payment_method,
    senior_segment,
    tenure_cohort,
    tenure_months,
    monthly_charges,
    annual_revenue_run_rate,
    calibrated_churn_prob_pct,
    expected_mrr_loss_usd,
    expected_arr_loss_usd
FROM prioritized_queue
WHERE intervention_tier IN ('Tier 1: High Risk (Call)', 'Tier 2: Elevated (Email)')
  AND tier_priority_rank <= 25
ORDER BY intervention_tier ASC, tier_priority_rank ASC;
