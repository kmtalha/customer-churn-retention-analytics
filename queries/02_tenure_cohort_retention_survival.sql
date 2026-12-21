-- ============================================================================
-- Query 02: Tenure Cohort Retention & Window-Based Survival Curve
-- Engine: DuckDB / ANSI SQL (Strictly Read-Only, Multi-Table Star-Schema JOIN)
-- Tables: fact_billing INNER JOIN dim_subscriptions INNER JOIN dim_customers
-- Purpose: Measure cohort retention, MRR churn, Fiber share, cumulative MRR loss,
--          and cohort-over-cohort retention improvement using CTEs & Window Functions.
-- ============================================================================

WITH cohort_base AS (
    SELECT
        b.tenure_cohort_order,
        b.tenure_cohort,
        COUNT(*)                                                            AS cohort_customers,
        SUM(b.churn_flag)                                                   AS churned_customers,
        COUNT(*) - SUM(b.churn_flag)                                        AS retained_customers,
        ROUND(
            100.0 * SUM(CASE WHEN s.internet_service = 'Fiber optic' THEN 1 ELSE 0 END)
            / NULLIF(COUNT(*), 0),
            2
        )                                                                   AS fiber_share_pct,
        ROUND(
            100.0 * SUM(c.senior_citizen) / NULLIF(COUNT(*), 0),
            2
        )                                                                   AS senior_share_pct,
        ROUND(SUM(b.monthly_charges), 2)                                    AS cohort_mrr_usd,
        ROUND(SUM(b.mrr_lost), 2)                                           AS churned_mrr_usd,
        ROUND(SUM(b.arr_lost), 2)                                           AS churned_arr_usd,
        ROUND(AVG(b.monthly_charges), 2)                                    AS avg_arpu_usd,
        ROUND(AVG(b.tenure_months), 2)                                      AS avg_tenure_months
    FROM read_csv_auto('data/warehouse/fact_billing.csv') AS b
    INNER JOIN read_csv_auto('data/warehouse/dim_subscriptions.csv') AS s
        ON b.customer_id = s.customer_id
    INNER JOIN read_csv_auto('data/warehouse/dim_customers.csv') AS c
        ON b.customer_id = c.customer_id
    GROUP BY b.tenure_cohort_order, b.tenure_cohort
),

cohort_enriched AS (
    SELECT
        tenure_cohort_order,
        tenure_cohort,
        cohort_customers,
        churned_customers,
        retained_customers,
        fiber_share_pct,
        senior_share_pct,
        ROUND(100.0 * churned_customers / NULLIF(cohort_customers, 0), 2)   AS logo_churn_pct,
        ROUND(100.0 * retained_customers / NULLIF(cohort_customers, 0), 2)  AS retention_rate_pct,
        cohort_mrr_usd,
        churned_mrr_usd,
        churned_arr_usd,
        ROUND(100.0 * churned_mrr_usd / NULLIF(cohort_mrr_usd, 0), 2)       AS mrr_churn_pct,
        ROUND(
            100.0 * churned_mrr_usd / NULLIF(SUM(churned_mrr_usd) OVER (), 0),
            2
        )                                                                   AS share_of_total_mrr_loss_pct,
        ROUND(
            100.0 * SUM(churned_mrr_usd) OVER (
                ORDER BY tenure_cohort_order
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) / NULLIF(SUM(churned_mrr_usd) OVER (), 0),
            2
        )                                                                   AS cumulative_mrr_loss_share_pct,
        LAG(ROUND(100.0 * retained_customers / NULLIF(cohort_customers, 0), 2))
            OVER (ORDER BY tenure_cohort_order)                             AS prev_cohort_retention_pct,
        avg_arpu_usd,
        avg_tenure_months
    FROM cohort_base
)

SELECT
    tenure_cohort_order,
    tenure_cohort,
    cohort_customers,
    churned_customers,
    logo_churn_pct,
    retention_rate_pct,
    ROUND(retention_rate_pct - prev_cohort_retention_pct, 2) AS retention_lift_vs_prev_pp,
    fiber_share_pct,
    senior_share_pct,
    cohort_mrr_usd,
    churned_mrr_usd,
    churned_arr_usd,
    mrr_churn_pct,
    share_of_total_mrr_loss_pct,
    cumulative_mrr_loss_share_pct,
    avg_arpu_usd,
    avg_tenure_months
FROM cohort_enriched
ORDER BY tenure_cohort_order;
