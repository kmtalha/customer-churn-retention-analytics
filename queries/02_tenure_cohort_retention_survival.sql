-- ============================================================================
-- Query 02: Tenure Cohort Retention & Window-Based Survival Curve
-- Engine: DuckDB / ANSI SQL (Strictly Read-Only)
-- Purpose: Measure cohort-level retention, MRR churn, cumulative churn share,
--          and cohort-over-cohort retention improvement using CTEs & Window Functions.
-- ============================================================================

WITH cohort_base AS (
    SELECT
        tenure_cohort_order,
        tenure_cohort,
        COUNT(*)                                    AS cohort_customers,
        SUM(churn_flag)                             AS churned_customers,
        COUNT(*) - SUM(churn_flag)                  AS retained_customers,
        ROUND(SUM(monthly_charges), 2)              AS cohort_mrr_usd,
        ROUND(SUM(mrr_lost), 2)                     AS churned_mrr_usd,
        ROUND(SUM(arr_lost), 2)                     AS churned_arr_usd,
        ROUND(AVG(monthly_charges), 2)              AS avg_arpu_usd,
        ROUND(AVG(tenure_months), 2)                AS avg_tenure_months
    FROM read_csv_auto('analysis/cleaned_data.csv')
    GROUP BY tenure_cohort_order, tenure_cohort
),

cohort_enriched AS (
    SELECT
        tenure_cohort_order,
        tenure_cohort,
        cohort_customers,
        churned_customers,
        retained_customers,
        ROUND(100.0 * churned_customers / NULLIF(cohort_customers, 0), 2)   AS logo_churn_pct,
        ROUND(100.0 * retained_customers / NULLIF(cohort_customers, 0), 2)  AS retention_rate_pct,
        cohort_mrr_usd,
        churned_mrr_usd,
        churned_arr_usd,
        ROUND(100.0 * churned_mrr_usd / NULLIF(cohort_mrr_usd, 0), 2)       AS mrr_churn_pct,
        -- Window functions: share of total churned MRR & cumulative MRR loss curve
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
        -- Window function: survival gain vs. previous lifecycle cohort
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
