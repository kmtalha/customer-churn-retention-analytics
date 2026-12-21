-- ============================================================================
-- Query 03: Segment Pareto Analysis (Contract x Internet Service)
-- Engine: DuckDB / ANSI SQL (Strictly Read-Only, Multi-Table Star-Schema JOIN)
-- Tables: fact_billing INNER JOIN dim_subscriptions
-- Purpose: Rank cross-segments by Churned MRR & ARR using Window Functions
--          to surface Pareto concentration of revenue leakage.
-- ============================================================================

WITH segment_metrics AS (
    SELECT
        s.contract_type,
        s.internet_service,
        s.contract_type || ' | ' || s.internet_service  AS segment_name,
        COUNT(*)                                        AS customers,
        SUM(b.churn_flag)                               AS churned_customers,
        ROUND(SUM(b.monthly_charges), 2)                AS total_mrr_usd,
        ROUND(SUM(b.mrr_lost), 2)                       AS churned_mrr_usd,
        ROUND(SUM(b.arr_lost), 2)                       AS churned_arr_usd,
        ROUND(AVG(b.monthly_charges), 2)                AS avg_arpu_usd,
        ROUND(AVG(b.tenure_months), 2)                  AS avg_tenure_months,
        ROUND(AVG(s.addon_count), 2)                    AS avg_addon_count
    FROM read_csv_auto('data/warehouse/fact_billing.csv') AS b
    INNER JOIN read_csv_auto('data/warehouse/dim_subscriptions.csv') AS s
        ON b.customer_id = s.customer_id
    GROUP BY s.contract_type, s.internet_service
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
        avg_tenure_months,
        avg_addon_count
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
    avg_tenure_months,
    avg_addon_count
FROM pareto_ranked
ORDER BY mrr_loss_rank;
