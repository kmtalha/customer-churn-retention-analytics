"""
Build and execute notebooks/01_telco_churn_cohort_revenue_at_risk.ipynb.

Executes every code cell sequentially in a real Python namespace, captures actual
stdout and embedded PNG plots from images/ into valid nbformat v4.5 JSON cell outputs,
and fails loudly if any cell raises an exception.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_NB = ROOT_DIR / "notebooks" / "01_telco_churn_cohort_revenue_at_risk.ipynb"


def _md_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _exec_code_cell(
    code: str,
    ns: dict[str, Any],
    exec_count: int,
    embed_image: Path | None = None,
) -> dict[str, Any]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, f"<cell-{exec_count}>", "exec"), ns, ns)
    stdout_text = buf.getvalue()

    outputs: list[dict[str, Any]] = []
    if stdout_text:
        outputs.append(
            {
                "name": "stdout",
                "output_type": "stream",
                "text": stdout_text.splitlines(keepends=True),
            }
        )
    if embed_image is not None and embed_image.exists():
        b64 = base64.b64encode(embed_image.read_bytes()).decode("ascii")
        outputs.append(
            {
                "data": {
                    "image/png": b64,
                    "text/plain": [f"<Figure: {embed_image.name}>"],
                },
                "metadata": {},
                "output_type": "display_data",
            }
        )

    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def build_and_execute_notebook() -> Path:
    ns: dict[str, Any] = {"__name__": "__notebook__"}
    cells: list[dict[str, Any]] = []
    step = 0

    cells.append(
        _md_cell(
            """
# Telco Customer Churn, Cohort Retention & Revenue-at-Risk Analytics
**End-to-End Portfolio Notebook:** Relational Warehouse Normalization, Multi-Table DuckDB SQL Joins, Kaplan-Meier Cohort Survival, Multivariate Logistic Regression vs. HC3 LPM Confounding Audit, Calibrated PR-Tuned Machine Learning, and Net ROI Sensitivity Analysis.
            """
        )
    )

    step += 1
    cells.append(
        _exec_code_cell(
            """
import json
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "data").exists():
    ROOT = ROOT.parent

df = pd.read_csv(ROOT / "analysis" / "telco_churn_bi_ready.csv")
summary = json.loads((ROOT / "analysis" / "state" / "03_eda_summary.json").read_text(encoding="utf-8"))

print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("Accounting Reconciliation:", json.dumps(summary["accounting_reconciliation"], indent=2))
            """,
            ns,
            step,
        )
    )

    cells.append(
        _md_cell(
            """
## 1. Multi-Table Relational SQL Scorecard & Pareto Leakage
We execute `queries/01_executive_kpi_and_revenue_at_risk.sql` (`fact_billing` ⋈ `dim_customers` ⋈ `dim_subscriptions`) in DuckDB to confirm zero fan-out duplication.
            """
        )
    )

    step += 1
    cells.append(
        _exec_code_cell(
            """
con = duckdb.connect(":memory:")
sql_01 = (ROOT / "queries" / "01_executive_kpi_and_revenue_at_risk.sql").read_text(encoding="utf-8")
sql_01_local = sql_01.replace("data/warehouse/", (ROOT / "data" / "warehouse").as_posix() + "/")
print(con.sql(sql_01_local).df().T.to_string(header=["Verified SQL Value"]))
            """,
            ns,
            step,
            embed_image=ROOT_DIR / "images" / "01_logo_vs_mrr_churn_pareto.png",
        )
    )

    cells.append(
        _md_cell(
            """
## 2. Tenure Cohort Survival & Right-Censoring Verification
Executing `queries/02_tenure_cohort_retention_survival.sql` (3-table JOIN + Window Functions `SUM() OVER`, `LAG()`).
            """
        )
    )

    step += 1
    cells.append(
        _exec_code_cell(
            """
sql_02 = (ROOT / "queries" / "02_tenure_cohort_retention_survival.sql").read_text(encoding="utf-8")
sql_02_local = sql_02.replace("data/warehouse/", (ROOT / "data" / "warehouse").as_posix() + "/")
cohort_df = con.sql(sql_02_local).df()
print(cohort_df[["tenure_cohort", "cohort_customers", "logo_churn_pct", "retention_rate_pct", "fiber_share_pct", "cumulative_mrr_loss_share_pct"]].to_string(index=False))
            """,
            ns,
            step,
            embed_image=ROOT_DIR / "images" / "02_cohort_survival_kaplan_meier.png",
        )
    )

    cells.append(
        _md_cell(
            """
## 3. Multivariate Logistic Regression vs. HC3 LPM & Multicollinearity Diagnostics
We compare bounded **Multivariate Logistic Regression (Odds Ratios & Average Marginal Effects)** against HC3 LPM, report LPM's out-of-bounds negative predictions (`15.26%`), and document why `MonthlyCharges` (`VIF = 9.19`) requires a controlled pricing A/B test to separate pure price elasticity from Fiber Optic service quality.
            """
        )
    )

    step += 1
    cells.append(
        _exec_code_cell(
            """
cc = summary["confounding_control"]
print("LPM Out-of-Bounds Diagnostics:", cc["lpm_out_of_bounds_diagnostics"])
print("Logit McFadden Pseudo-R2:", cc["logit_mcfadden_pseudo_r2"])
eff_df = pd.DataFrame(cc["controlled_effects"])[["predictor", "lpm_effect_pp", "logit_ame_pp", "logit_odds_ratio", "logit_p_value", "vif"]]
print(eff_df.sort_values("logit_ame_pp", ascending=False).to_string(index=False))
            """,
            ns,
            step,
            embed_image=ROOT_DIR / "images" / "03_lpm_vs_logit_confounding_audit.png",
        )
    )

    cells.append(
        _md_cell(
            """
## 4. Product Stickiness & Payment Friction Pareto (Multi-Table SQL)
            """
        )
    )

    step += 1
    cells.append(
        _exec_code_cell(
            """
sql_03 = (ROOT / "queries" / "03_segment_pareto_and_window_ranking.sql").read_text(encoding="utf-8")
sql_03_local = sql_03.replace("data/warehouse/", (ROOT / "data" / "warehouse").as_posix() + "/")
print(con.sql(sql_03_local).df()[["mrr_loss_rank", "segment_name", "customers", "churn_rate_pct", "churned_mrr_usd", "cumulative_pareto_mrr_pct"]].head(6).to_string(index=False))
            """,
            ns,
            step,
            embed_image=ROOT_DIR / "images" / "04_security_support_and_payment_risk.png",
        )
    )

    cells.append(
        _md_cell(
            """
## 5. Calibrated ML Churn Modeling (Brier Score, ECE & PR-Curve Threshold Tuning)
We benchmark 4 models including **Sigmoid-Calibrated HistGradientBoosting** (`Brier = 0.1359`, `ECE = 0.0135` — 45% lower calibration error than raw HGB) with CV out-of-fold PR-curve threshold tuning (`0.3397`).
            """
        )
    )

    step += 1
    cells.append(
        _exec_code_cell(
            """
mc_df = pd.DataFrame(summary["predictive_metrics"]["model_comparison"])
cols_show = ["model", "pr_auc", "roc_auc", "brier_score", "calibration_ece", "pr_tuned_threshold", "tuned_precision", "tuned_recall", "tuned_f1"]
print(mc_df[cols_show].to_string(index=False))
            """,
            ns,
            step,
            embed_image=ROOT_DIR / "images" / "05_ml_pr_curve_and_calibration.png",
        )
    )

    cells.append(
        _md_cell(
            """
## 6. 2-Tier CRM Prioritization Queue (4-Table SQL JOIN) & Net ROI Sensitivity
Executing `queries/04_active_customer_risk_prioritization.sql` (`NTILE(10)` `risk_decile` + `DENSE_RANK()` `tier_priority_rank`) and reviewing Net ROI after outreach and True Positive + False Positive offer costs.
            """
        )
    )

    step += 1
    cells.append(
        _exec_code_cell(
            """
sql_04 = (ROOT / "queries" / "04_active_customer_risk_prioritization.sql").read_text(encoding="utf-8")
sql_04_local = sql_04.replace("data/warehouse/", (ROOT / "data" / "warehouse").as_posix() + "/")
queue_df = con.sql(sql_04_local).df()
print("Top 10 Prioritized Active CRM Accounts (Query 04):")
print(queue_df[["intervention_tier", "tier_priority_rank", "risk_decile", "customer_id", "contract_type", "calibrated_churn_prob_pct", "expected_arr_loss_usd"]].head(10).to_string(index=False))

print("\\nNet ROI Sensitivity Table (After Outreach + TP & FP Offer Costs):")
roi_df = pd.DataFrame(summary["predictive_metrics"]["two_tier_policy_and_net_roi"]["net_roi_sensitivity_table"])
print(roi_df[["save_rate_pct", "combined_gross_saved_arr_usd", "combined_total_cost_usd", "combined_fp_leakage_cost_usd", "combined_net_arr_usd", "combined_net_roi_pct"]].to_string(index=False))
            """,
            ns,
            step,
            embed_image=ROOT_DIR / "images" / "06_two_tier_policy_net_roi.png",
        )
    )

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return OUT_NB


if __name__ == "__main__":
    out = build_and_execute_notebook()
    print(json.dumps({"notebook_executed_and_saved": str(out.relative_to(ROOT_DIR)).replace("\\", "/")}, indent=2))
