-- ============================================================================
-- Query 03: Segment Pareto Analysis (Contract x Internet Service)
-- Engine: DuckDB / ANSI SQL (Strictly Read-Only)
-- Purpose: Rank cross-segments by Churned MRR & ARR using Window Functions
--          to surface Pareto concentration of revenue leakage.
-- ============================================================================

WITH segment_metrics AS (
    SELECT
        contract_type,
        internet_service,
        contract_type || ' | ' || internet_service  AS segment_name,
        COUNT(*)                                    AS customers,
        SUM(churn_flag)                             AS churned_customers,
        ROUND(SUM(monthly_charges), 2)              AS total_mrr_usd,
        ROUND(SUM(mrr_lost), 2)                     AS churned_mrr_usd,
        ROUND(SUM(arr_lost), 2)                     AS churned_arr_usd,
        ROUND(AVG(monthly_charges), 2)              AS avg_arpu_usd,
        ROUND(AVG(tenure_months), 2)                AS avg_tenure_months
    FROM read_csv_auto('analysis/cleaned_data.csv')
    GROUP BY contract_type, internet_service
),

pareto_ranked AS (
    SELECT
        RANK() OVER (ORDER BY churned_mrr_usd DESC)                         AS mrr_loss_rank,
        segment_name,
        customers,
        churned_customers,
        ROUND(100.0 * churned_customers / NULLIF(customers, 0), 2)          AS churn_rate_pct,
        total_mrr_usd,
        churned_mrr_usd,
        churned_arr_usd,
        ROUND(100.0 * churned_mrr_usd / NULLIF(total_mrr_usd, 0), 2)        AS mrr_churn_rate_pct,
        ROUND(
            100.0 * churned_mrr_usd / NULLIF(SUM(churned_mrr_usd) OVER (), 0),
            2
        )                                                                   AS share_of_churned_mrr_pct,
        ROUND(
            100.0 * SUM(churned_mrr_usd) OVER (
                ORDER BY churned_mrr_usd DESC
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) / NULLIF(SUM(churned_mrr_usd) OVER (), 0),
            2
        )                                                                   AS cumulative_pareto_mrr_pct,
        avg_arpu_usd,
        avg_tenure_months
    FROM segment_metrics
)

SELECT
    mrr_loss_rank,
    segment_name,
    customers,
    churned_customers,
    churn_rate_pct,
    total_mrr_usd,
    churned_mrr_usd,
    churned_arr_usd,
    mrr_churn_rate_pct,
    share_of_churned_mrr_pct,
    cumulative_pareto_mrr_pct,
    avg_arpu_usd,
    avg_tenure_months
FROM pareto_ranked
ORDER BY mrr_loss_rank;
