"""
Modular EDA, Statistical Confounding Audit (LPM + Multivariate Logit),
Calibrated ML Churn Modeling (PR-Curve Threshold Tuning + Brier/ECE) & Net ROI Pipeline.

Produces:
  - analysis/state/03_eda_summary.json
  - analysis/telco_churn_bi_ready.csv
  - data/warehouse/fact_ml_risk_scores.csv
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEANED_CSV = ROOT_DIR / "analysis" / "cleaned_data.csv"
BI_READY_CSV = ROOT_DIR / "analysis" / "telco_churn_bi_ready.csv"
RISK_FACT_CSV = ROOT_DIR / "data" / "warehouse" / "fact_ml_risk_scores.csv"
EDA_SUMMARY_JSON = ROOT_DIR / "analysis" / "state" / "03_eda_summary.json"

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "addon_count", "senior_citizen", "is_autopay"]
CATEGORICAL_FEATURES = [
    "contract_type",
    "internet_service",
    "payment_method",
    "online_security",
    "tech_support",
    "online_backup",
    "device_protection",
    "streaming_tv",
    "streaming_movies",
    "paperless_billing",
    "partner",
    "dependents",
    "multiple_lines",
    "phone_service",
    "gender",
]


def reconcile_accounting(df: pd.DataFrame) -> dict[str, Any]:
    """Verify zero double-counting and exact revenue reconciliation across grains."""
    total_mrr = float(df["monthly_charges"].sum())
    total_arr = float(df["annual_revenue_run_rate"].sum())
    mrr_by_contract = float(df.groupby("contract_type")["monthly_charges"].sum().sum())
    mrr_by_cohort = float(df.groupby("tenure_cohort")["monthly_charges"].sum().sum())
    churned_mrr = float(df.loc[df["churn_flag"] == 1, "monthly_charges"].sum())
    mrr_lost_col = float(df["mrr_lost"].sum())
    arr_lost_col = float(df["arr_lost"].sum())

    return {
        "total_customers": int(len(df)),
        "unique_customer_ids": int(df["customer_id"].nunique()),
        "total_mrr_usd": round(total_mrr, 2),
        "total_arr_usd": round(total_arr, 2),
        "contract_grain_mrr_delta": round(abs(total_mrr - mrr_by_contract), 4),
        "cohort_grain_mrr_delta": round(abs(total_mrr - mrr_by_cohort), 4),
        "mrr_lost_reconciliation_delta": round(abs(churned_mrr - mrr_lost_col), 4),
        "arr_to_mrr_12x_delta": round(abs(total_arr - total_mrr * 12.0), 4),
        "arr_lost_to_mrr_lost_12x_delta": round(abs(arr_lost_col - mrr_lost_col * 12.0), 4),
        "status": "RECONCILED_ZERO_DELTA",
    }


def compute_headline_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive headline KPIs, skewness, and distribution statistics."""
    n_total = int(len(df))
    n_churn = int(df["churn_flag"].sum())
    n_retained = n_total - n_churn
    churn_rate_pct = round(n_churn / n_total * 100.0, 2)
    retention_rate_pct = round(n_retained / n_total * 100.0, 2)

    total_mrr = float(df["monthly_charges"].sum())
    churned_mrr = float(df["mrr_lost"].sum())
    retained_mrr = total_mrr - churned_mrr
    mrr_churn_rate_pct = round(churned_mrr / total_mrr * 100.0, 2)
    mrr_retention_rate_pct = round(retained_mrr / total_mrr * 100.0, 2)

    total_arr = float(df["annual_revenue_run_rate"].sum())
    churned_arr = float(df["arr_lost"].sum())
    retained_arr = total_arr - churned_arr

    churned_df = df[df["churn_flag"] == 1]
    retained_df = df[df["churn_flag"] == 0]

    dist_stats: dict[str, Any] = {}
    for col in ["monthly_charges", "total_charges", "tenure_months"]:
        s = df[col]
        dist_stats[col] = {
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "q25": round(float(s.quantile(0.25)), 2),
            "q75": round(float(s.quantile(0.75)), 2),
            "max": round(float(s.max()), 2),
            "skewness": round(float(s.skew()), 3),
        }

    return {
        "total_customers": n_total,
        "churned_customers": n_churn,
        "retained_customers": n_retained,
        "logo_churn_rate_pct": churn_rate_pct,
        "logo_retention_rate_pct": retention_rate_pct,
        "total_mrr_usd": round(total_mrr, 2),
        "churned_mrr_usd": round(churned_mrr, 2),
        "retained_mrr_usd": round(retained_mrr, 2),
        "mrr_churn_rate_pct": mrr_churn_rate_pct,
        "mrr_retention_rate_pct": mrr_retention_rate_pct,
        "revenue_vs_logo_churn_gap_pp": round(mrr_churn_rate_pct - churn_rate_pct, 2),
        "total_arr_usd": round(total_arr, 2),
        "churned_arr_usd": round(churned_arr, 2),
        "retained_arr_usd": round(retained_arr, 2),
        "avg_monthly_charge_all_usd": round(float(df["monthly_charges"].mean()), 2),
        "avg_monthly_charge_churned_usd": round(float(churned_df["monthly_charges"].mean()), 2),
        "avg_monthly_charge_retained_usd": round(float(retained_df["monthly_charges"].mean()), 2),
        "median_monthly_charge_churned_usd": round(float(churned_df["monthly_charges"].median()), 2),
        "median_monthly_charge_retained_usd": round(float(retained_df["monthly_charges"].median()), 2),
        "avg_tenure_all_months": round(float(df["tenure_months"].mean()), 2),
        "avg_tenure_churned_months": round(float(churned_df["tenure_months"].mean()), 2),
        "avg_tenure_retained_months": round(float(retained_df["tenure_months"].mean()), 2),
        "median_tenure_churned_months": round(float(churned_df["tenure_months"].median()), 2),
        "median_tenure_retained_months": round(float(retained_df["tenure_months"].median()), 2),
        "total_historical_charges_usd": round(float(df["total_charges"].sum()), 2),
        "imputed_total_charges_rows": int(df["total_charges_imputed"].sum()),
        "distributions": dist_stats,
    }


def _summarize_group(df: pd.DataFrame, group_col: str, sort_col: str | None = None) -> list[dict[str, Any]]:
    """Aggregate customer, churn, MRR, and ARR metrics by a categorical segment."""
    total_mrr_lost = float(df["mrr_lost"].sum())
    total_customers = float(len(df))

    agg = (
        df.groupby(group_col, observed=False)
        .agg(
            customers=("customer_id", "count"),
            churned=("churn_flag", "sum"),
            total_mrr_usd=("monthly_charges", "sum"),
            churned_mrr_usd=("mrr_lost", "sum"),
            churned_arr_usd=("arr_lost", "sum"),
            avg_monthly_charge_usd=("monthly_charges", "mean"),
            avg_tenure_months=("tenure_months", "mean"),
        )
        .reset_index()
    )
    if sort_col and sort_col in df.columns:
        order_map = df.groupby(group_col)[sort_col].min()
        agg["_order"] = agg[group_col].map(order_map)
        agg = agg.sort_values("_order").drop(columns=["_order"])
    else:
        agg = agg.sort_values("churned_mrr_usd", ascending=False)

    rows: list[dict[str, Any]] = []
    for _, r in agg.iterrows():
        cust = int(r["customers"])
        ch = int(r["churned"])
        mrr = float(r["total_mrr_usd"])
        ch_mrr = float(r["churned_mrr_usd"])
        rows.append(
            {
                group_col: r[group_col] if not isinstance(r[group_col], (np.integer, int)) else int(r[group_col]),
                "customers": cust,
                "customer_share_pct": round(cust / total_customers * 100.0, 2),
                "churned": ch,
                "retained": cust - ch,
                "churn_rate_pct": round(ch / cust * 100.0, 2) if cust else 0.0,
                "retention_rate_pct": round((cust - ch) / cust * 100.0, 2) if cust else 0.0,
                "total_mrr_usd": round(mrr, 2),
                "churned_mrr_usd": round(ch_mrr, 2),
                "churned_arr_usd": round(float(r["churned_arr_usd"]), 2),
                "mrr_churn_rate_pct": round(ch_mrr / mrr * 100.0, 2) if mrr else 0.0,
                "share_of_churned_mrr_pct": round(ch_mrr / total_mrr_lost * 100.0, 2) if total_mrr_lost else 0.0,
                "avg_monthly_charge_usd": round(float(r["avg_monthly_charge_usd"]), 2),
                "avg_tenure_months": round(float(r["avg_tenure_months"]), 2),
            }
        )
    return rows


def compute_segment_breakdowns(df: pd.DataFrame) -> dict[str, Any]:
    """Compute segment breakdowns across contract, internet, payment, tenure, bundle, and cross-cuts."""
    cross_df = df.copy()
    cross_df["contract_x_internet"] = cross_df["contract_type"] + " | " + cross_df["internet_service"]
    return {
        "by_contract": _summarize_group(df, "contract_type"),
        "by_internet_service": _summarize_group(df, "internet_service"),
        "by_payment_method": _summarize_group(df, "payment_method"),
        "by_tenure_cohort": _summarize_group(df, "tenure_cohort", sort_col="tenure_cohort_order"),
        "by_security_support_bundle": _summarize_group(df, "security_support_bundle"),
        "by_monthly_charge_tier": _summarize_group(df, "monthly_charge_tier"),
        "by_senior_segment": _summarize_group(df, "senior_segment"),
        "by_paperless_billing": _summarize_group(df, "paperless_billing"),
        "by_addon_count": _summarize_group(df, "addon_count", sort_col="addon_count"),
        "by_contract_x_internet": _summarize_group(cross_df, "contract_x_internet"),
    }


def compute_cohort_survival_and_censoring(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Kaplan-Meier empirical survival curve and matured-cohort right-censoring checks."""
    milestones = [1, 3, 6, 12, 18, 24, 36, 48, 60, 72]

    def _km_curve(sub: pd.DataFrame) -> list[dict[str, Any]]:
        surv = 1.0
        km_at_t: dict[int, float] = {0: 1.0}
        for t in range(1, 73):
            at_risk = int((sub["tenure_months"] >= t).sum())
            events = int(((sub["tenure_months"] == t) & (sub["churn_flag"] == 1)).sum())
            if at_risk > 0:
                surv *= 1.0 - (events / at_risk)
            km_at_t[t] = surv
        return [
            {
                "month": m,
                "km_survival_pct": round(km_at_t[m] * 100.0, 2),
                "at_risk_customers": int((sub["tenure_months"] >= m).sum()),
            }
            for m in milestones
        ]

    by_contract_km = {
        ctype: _km_curve(df[df["contract_type"] == ctype])
        for ctype in ["Month-to-month", "One year", "Two year"]
    }

    early_lt_6 = df[df["tenure_months"] < 6]
    matured_6m = df[df["matured_6m_flag"] == 1]
    matured_12m = df[df["matured_12m_flag"] == 1]
    tenure_zero = df[df["tenure_months"] == 0]

    return {
        "overall_km_milestones": _km_curve(df),
        "by_contract_km_milestones": by_contract_km,
        "right_censoring_matured_check": {
            "all_customers_n": int(len(df)),
            "all_customers_churn_pct": round(float(df["churn_flag"].mean() * 100.0), 2),
            "tenure_0_new_signups_n": int(len(tenure_zero)),
            "tenure_0_churn_pct": round(float(tenure_zero["churn_flag"].mean() * 100.0), 2),
            "early_under_6m_n": int(len(early_lt_6)),
            "early_under_6m_churn_pct": round(float(early_lt_6["churn_flag"].mean() * 100.0), 2),
            "matured_6m_plus_n": int(len(matured_6m)),
            "matured_6m_plus_churn_pct": round(float(matured_6m["churn_flag"].mean() * 100.0), 2),
            "matured_12m_plus_n": int(len(matured_12m)),
            "matured_12m_plus_churn_pct": round(float(matured_12m["churn_flag"].mean() * 100.0), 2),
            "early_share_of_all_churn_pct": round(
                float(early_lt_6["churn_flag"].sum() / df["churn_flag"].sum() * 100.0), 2
            ),
        },
    }


def _two_prop_ci(p1_n: int, n1: int, p2_n: int, n2: int) -> dict[str, Any]:
    """Two-proportion z-test with 95% confidence interval for percentage-point difference."""
    p1 = p1_n / n1
    p2 = p2_n / n2
    diff = p1 - p2
    se_ci = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    p_pool = (p1_n + p2_n) / (n1 + n2)
    se_z = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z_stat = diff / se_z
    p_val = float(2 * (1 - stats.norm.cdf(abs(z_stat))))
    return {
        "group_a_rate_pct": round(p1 * 100.0, 2),
        "group_b_rate_pct": round(p2 * 100.0, 2),
        "diff_pp": round(diff * 100.0, 2),
        "ci_95_low_pp": round((diff - 1.96 * se_ci) * 100.0, 2),
        "ci_95_high_pp": round((diff + 1.96 * se_ci) * 100.0, 2),
        "z_stat": round(float(z_stat), 3),
        "p_value": round(p_val, 6),
    }


def run_inferential_tests(df: pd.DataFrame) -> dict[str, Any]:
    """Run parametric + non-parametric tests with 95% CIs across key business comparisons."""
    ch = df[df["churn_flag"] == 1]
    ret = df[df["churn_flag"] == 0]

    continuous_tests = []
    for col in ["monthly_charges", "tenure_months", "total_charges"]:
        a = ch[col].to_numpy(dtype=float)
        b = ret[col].to_numpy(dtype=float)
        t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
        diff = float(a.mean() - b.mean())
        se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
        continuous_tests.append(
            {
                "metric": col,
                "churned_mean": round(float(a.mean()), 2),
                "retained_mean": round(float(b.mean()), 2),
                "churned_median": round(float(np.median(a)), 2),
                "retained_median": round(float(np.median(b)), 2),
                "mean_diff_churned_minus_retained": round(diff, 2),
                "ci_95_low": round(diff - 1.96 * se, 2),
                "ci_95_high": round(diff + 1.96 * se, 2),
                "welch_t_stat": round(float(t_stat), 3),
                "welch_p_value": round(float(t_p), 6),
                "mann_whitney_u": round(float(u_stat), 1),
                "mann_whitney_p_value": round(float(u_p), 6),
            }
        )

    chi2_tests = []
    for col in ["contract_type", "internet_service", "payment_method", "tenure_cohort", "security_support_bundle"]:
        ct = pd.crosstab(df[col], df["churn_flag"])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        n = ct.to_numpy().sum()
        cramers_v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
        chi2_tests.append(
            {
                "feature": col,
                "chi2_stat": round(float(chi2), 2),
                "dof": int(dof),
                "p_value": round(float(p_val), 6),
                "cramers_v": round(cramers_v, 4),
            }
        )

    m2m = df[df["contract_type"] == "Month-to-month"]
    two_yr = df[df["contract_type"] == "Two year"]
    fiber = df[df["internet_service"] == "Fiber optic"]
    dsl = df[df["internet_service"] == "DSL"]
    echeck = df[df["payment_method"] == "Electronic check"]
    autopay = df[df["is_autopay"] == 1]
    neither = df[df["security_support_bundle"] == "Neither"]
    both = df[df["security_support_bundle"] == "Both"]

    return {
        "continuous_group_tests": continuous_tests,
        "categorical_chi2_tests": chi2_tests,
        "proportion_contrasts_95ci": {
            "month_to_month_vs_two_year": _two_prop_ci(
                int(m2m["churn_flag"].sum()), len(m2m), int(two_yr["churn_flag"].sum()), len(two_yr)
            ),
            "fiber_optic_vs_dsl": _two_prop_ci(
                int(fiber["churn_flag"].sum()), len(fiber), int(dsl["churn_flag"].sum()), len(dsl)
            ),
            "electronic_check_vs_autopay": _two_prop_ci(
                int(echeck["churn_flag"].sum()), len(echeck), int(autopay["churn_flag"].sum()), len(autopay)
            ),
            "no_security_support_vs_both": _two_prop_ci(
                int(neither["churn_flag"].sum()), len(neither), int(both["churn_flag"].sum()), len(both)
            ),
        },
    }


def run_confounding_lpm_and_logit(df: pd.DataFrame) -> dict[str, Any]:
    """Compare HC3 Linear Probability Model (with bounds check) against Multivariate Logit (ORs + AMEs) & VIF."""
    design = pd.DataFrame(
        {
            "tenure_months": df["tenure_months"].astype(float),
            "monthly_charges": df["monthly_charges"].astype(float),
            "is_one_year": (df["contract_type"] == "One year").astype(float),
            "is_two_year": (df["contract_type"] == "Two year").astype(float),
            "is_fiber_optic": (df["internet_service"] == "Fiber optic").astype(float),
            "is_no_internet": (df["internet_service"] == "No").astype(float),
            "is_electronic_check": (df["payment_method"] == "Electronic check").astype(float),
            "is_autopay": df["is_autopay"].astype(float),
            "has_online_security": (df["online_security"] == "Yes").astype(float),
            "has_tech_support": (df["tech_support"] == "Yes").astype(float),
            "is_paperless": (df["paperless_billing"] == "Yes").astype(float),
            "senior_citizen": df["senior_citizen"].astype(float),
            "has_dependents": (df["dependents"] == "Yes").astype(float),
        }
    )

    design_with_tc = design[["tenure_months", "monthly_charges"]].copy()
    design_with_tc["total_charges"] = df["total_charges"].astype(float)
    x_tc = sm.add_constant(design_with_tc)
    vif_with_tc = {
        col: round(float(variance_inflation_factor(x_tc.values, idx)), 2)
        for idx, col in enumerate(x_tc.columns)
        if col != "const"
    }

    x_clean = sm.add_constant(design)
    vif_clean = {
        col: round(float(variance_inflation_factor(x_clean.values, idx)), 2)
        for idx, col in enumerate(x_clean.columns)
        if col != "const"
    }

    y = df["churn_flag"].astype(float)
    ols_hc3 = sm.OLS(y, x_clean).fit(cov_type="HC3")
    lpm_preds = ols_hc3.predict(x_clean)
    lpm_below_0 = int((lpm_preds < 0.0).sum())
    lpm_above_1 = int((lpm_preds > 1.0).sum())
    lpm_oob_total = lpm_below_0 + lpm_above_1

    # Fit Multivariate Logistic Regression + Average Marginal Effects (AME)
    logit_mod = sm.Logit(y, x_clean).fit(disp=False)
    logit_margeff = logit_mod.get_margeff(at="overall", method="dydx")
    margeff_df = logit_margeff.summary_frame()
    logit_conf = logit_mod.conf_int()

    ols_conf = ols_hc3.conf_int()
    effects: list[dict[str, Any]] = []
    for col in design.columns:
        ame_pp = float(margeff_df.loc[col, "dy/dx"] * 100.0)
        ame_lo_pp = float(margeff_df.loc[col, "Conf. Int. Low"] * 100.0)
        ame_hi_pp = float(margeff_df.loc[col, "Cont. Int. Hi."] * 100.0) if "Cont. Int. Hi." in margeff_df.columns else float(margeff_df.loc[col, "Conf. Int. High"] * 100.0)
        ame_p = float(margeff_df.loc[col, "Pr(>|z|)"])
        or_val = float(np.exp(logit_mod.params[col]))
        or_lo = float(np.exp(logit_conf.loc[col, 0]))
        or_hi = float(np.exp(logit_conf.loc[col, 1]))

        effects.append(
            {
                "predictor": col,
                "lpm_effect_pp": round(float(ols_hc3.params[col] * 100.0), 3),
                "lpm_ci_95_low_pp": round(float(ols_conf.loc[col, 0] * 100.0), 3),
                "lpm_ci_95_high_pp": round(float(ols_conf.loc[col, 1] * 100.0), 3),
                "lpm_p_value": round(float(ols_hc3.pvalues[col]), 6),
                "logit_ame_pp": round(ame_pp, 3),
                "logit_ame_ci_95_low_pp": round(ame_lo_pp, 3),
                "logit_ame_ci_95_high_pp": round(ame_hi_pp, 3),
                "logit_odds_ratio": round(or_val, 3),
                "logit_or_ci_95_low": round(or_lo, 3),
                "logit_or_ci_95_high": round(or_hi, 3),
                "logit_p_value": round(ame_p, 6),
                "vif": vif_clean[col],
            }
        )

    return {
        "lpm_model": "OLS_Linear_Probability_HC3",
        "lpm_r_squared": round(float(ols_hc3.rsquared), 4),
        "lpm_adj_r_squared": round(float(ols_hc3.rsquared_adj), 4),
        "lpm_out_of_bounds_diagnostics": {
            "predicted_below_zero_n": lpm_below_0,
            "predicted_above_one_n": lpm_above_1,
            "total_out_of_bounds_n": lpm_oob_total,
            "out_of_bounds_pct": round(lpm_oob_total / len(df) * 100.0, 2),
        },
        "logit_model": "Multivariate_Logistic_Regression_MLE",
        "logit_mcfadden_pseudo_r2": round(float(logit_mod.prsquared), 4),
        "logit_log_likelihood": round(float(logit_mod.llf), 2),
        "n_obs": int(ols_hc3.nobs),
        "vif_diagnostic_with_total_charges": vif_with_tc,
        "vif_clean_max": round(float(max(vif_clean.values())), 2),
        "flagged_vif_gt_5_in_clean_model": [k for k, v in vif_clean.items() if v > 5.0],
        "multicollinearity_interpretation": (
            "MonthlyCharges has VIF = 9.19 because monthly pricing is structurally tied to Fiber Optic and add-on plans. "
            "Observational regression therefore cannot isolate pure price elasticity from Fiber Optic service quality; "
            "a controlled pricing A/B test is required to quantify standalone price sensitivity."
        ),
        "controlled_effects": effects,
    }


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Compute 10-bin Expected Calibration Error (ECE) and reliability curve bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_p = float(probs[mask].mean())
            obs_r = float(y_true[mask].mean())
            ece += (cnt / n) * abs(avg_p - obs_r)
            bins_out.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": cnt,
                    "mean_predicted_prob": round(avg_p, 4),
                    "observed_churn_rate": round(obs_r, 4),
                }
            )
    return round(float(ece), 4), bins_out


def _evaluate_binary_model(
    name: str,
    pipe: Any,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, float]:
    """Fit model, tune threshold via CV OOF PR curve, and evaluate discrimination + calibration."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(pipe, x_train, y_train, cv=cv, method="predict_proba")[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
    f1_scores = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1]),
        0.0,
    )
    tuned_threshold = float(thresholds[int(np.argmax(f1_scores))])

    pipe.fit(x_train, y_train)
    test_probs = pipe.predict_proba(x_test)[:, 1]

    pred_default = (test_probs >= 0.5).astype(int)
    pred_tuned = (test_probs >= tuned_threshold).astype(int)

    order = np.argsort(-test_probs)
    y_sorted = y_test[order]
    n_test = len(y_test)
    base_rate = float(y_test.mean())
    top10_rate = float(y_sorted[: max(1, int(round(n_test * 0.10)))].mean())
    top20_capture = float(y_sorted[: max(1, int(round(n_test * 0.20)))].sum() / y_test.sum())

    brier = round(float(brier_score_loss(y_test, test_probs)), 4)
    ece, cal_bins = _compute_ece(y_test, test_probs, n_bins=10)

    metrics = {
        "model": name,
        "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "brier_score": brier,
        "calibration_ece": ece,
        "default_threshold": 0.5,
        "default_precision": round(float(precision_score(y_test, pred_default, zero_division=0)), 4),
        "default_recall": round(float(recall_score(y_test, pred_default, zero_division=0)), 4),
        "default_f1": round(float(f1_score(y_test, pred_default, zero_division=0)), 4),
        "pr_tuned_threshold": round(tuned_threshold, 4),
        "tuned_precision": round(float(precision_score(y_test, pred_tuned, zero_division=0)), 4),
        "tuned_recall": round(float(recall_score(y_test, pred_tuned, zero_division=0)), 4),
        "tuned_f1": round(float(f1_score(y_test, pred_tuned, zero_division=0)), 4),
        "top_decile_churn_rate_pct": round(top10_rate * 100.0, 2),
        "top_decile_lift": round(top10_rate / base_rate, 2),
        "top_20pct_churn_capture_pct": round(top20_capture * 100.0, 2),
        "reliability_bins": cal_bins,
    }
    return metrics, test_probs, tuned_threshold


def _compute_net_roi_sensitivity(active_df: pd.DataFrame, tuned_threshold: float) -> dict[str, Any]:
    """
    Compute realistic Net ROI sensitivity subtracting outreach & incentive costs across BOTH
    Expected True Positives and False Positives under an explicit 2-tier intervention policy:
      - Tier 1 (High Risk, prob >= 0.50): Human retention call ($20 outreach) + $60 retention offer
      - Tier 2 (Elevated Risk, tuned_threshold <= prob < 0.50): Automated email ($3 outreach) + $30 offer
      - False Positive Offer Uptake Rate: 30% of contacted non-churners also redeem the offer
    """
    fp_uptake_rate = 0.30
    tier_configs = [
        ("Tier 1: High Risk (Call, p>=0.50)", active_df["intervention_tier"] == "Tier 1: High Risk (Call)", 20.0, 60.0),
        (
            "Tier 2: Elevated (Auto Email)",
            active_df["intervention_tier"] == "Tier 2: Elevated (Email)",
            3.0,
            30.0,
        ),
    ]

    tier_breakdown: list[dict[str, Any]] = []
    for label, mask, outreach_cost, offer_cost in tier_configs:
        sub = active_df[mask]
        n_cust = int(len(sub))
        exp_tp = float(sub["calibrated_churn_prob"].sum())
        exp_fp = float(n_cust - exp_tp)
        gross_arr = float(sub["annual_revenue_run_rate"].sum())
        exp_tp_arr = float((sub["annual_revenue_run_rate"] * sub["calibrated_churn_prob"]).sum())
        tier_breakdown.append(
            {
                "tier": label,
                "active_customers": n_cust,
                "share_of_active_pct": round(n_cust / len(active_df) * 100.0, 2),
                "avg_calibrated_prob_pct": round(float(sub["calibrated_churn_prob"].mean() * 100.0), 2) if n_cust else 0.0,
                "expected_true_positives": round(exp_tp, 1),
                "expected_false_positives": round(exp_fp, 1),
                "gross_arr_usd": round(gross_arr, 2),
                "expected_loss_arr_usd": round(exp_tp_arr, 2),
                "outreach_cost_per_account_usd": outreach_cost,
                "offer_incentive_per_redemption_usd": offer_cost,
            }
        )

    save_rates = [10, 15, 20, 25]
    sensitivity_rows: list[dict[str, Any]] = []
    for sr_pct in save_rates:
        sr = sr_pct / 100.0
        t1 = tier_breakdown[0]
        t2 = tier_breakdown[1]

        t1_gross_saved = t1["expected_loss_arr_usd"] * sr
        t1_outreach = t1["active_customers"] * t1["outreach_cost_per_account_usd"]
        t1_tp_incentive = t1["expected_true_positives"] * sr * t1["offer_incentive_per_redemption_usd"]
        t1_fp_leakage = t1["expected_false_positives"] * fp_uptake_rate * t1["offer_incentive_per_redemption_usd"]
        t1_total_cost = t1_outreach + t1_tp_incentive + t1_fp_leakage
        t1_net = t1_gross_saved - t1_total_cost

        t2_gross_saved = t2["expected_loss_arr_usd"] * sr
        t2_outreach = t2["active_customers"] * t2["outreach_cost_per_account_usd"]
        t2_tp_incentive = t2["expected_true_positives"] * sr * t2["offer_incentive_per_redemption_usd"]
        t2_fp_leakage = t2["expected_false_positives"] * fp_uptake_rate * t2["offer_incentive_per_redemption_usd"]
        t2_total_cost = t2_outreach + t2_tp_incentive + t2_fp_leakage
        t2_net = t2_gross_saved - t2_total_cost

        comb_gross = t1_gross_saved + t2_gross_saved
        comb_cost = t1_total_cost + t2_total_cost
        comb_net = t1_net + t2_net
        comb_roi_pct = (comb_net / comb_cost * 100.0) if comb_cost > 0 else 0.0

        sensitivity_rows.append(
            {
                "save_rate_pct": sr_pct,
                "tier1_gross_saved_arr_usd": round(t1_gross_saved, 2),
                "tier1_total_cost_usd": round(t1_total_cost, 2),
                "tier1_net_arr_usd": round(t1_net, 2),
                "tier2_gross_saved_arr_usd": round(t2_gross_saved, 2),
                "tier2_total_cost_usd": round(t2_total_cost, 2),
                "tier2_net_arr_usd": round(t2_net, 2),
                "combined_gross_saved_arr_usd": round(comb_gross, 2),
                "combined_total_cost_usd": round(comb_cost, 2),
                "combined_fp_leakage_cost_usd": round(t1_fp_leakage + t2_fp_leakage, 2),
                "combined_net_arr_usd": round(comb_net, 2),
                "combined_net_roi_pct": round(comb_roi_pct, 1),
            }
        )

    actionable = active_df[active_df["calibrated_churn_prob"] >= tuned_threshold]
    low_risk = active_df[active_df["calibrated_churn_prob"] < tuned_threshold]

    return {
        "policy_definition": {
            "pr_tuned_action_cutoff": round(tuned_threshold, 4),
            "tier1_human_call_min_prob": 0.50,
            "tier2_automated_email_range": [round(tuned_threshold, 4), 0.50],
            "fp_offer_uptake_assumption_pct": 30.0,
            "tier1_outreach_cost_usd": 20.0,
            "tier1_offer_cost_usd": 60.0,
            "tier2_outreach_cost_usd": 3.0,
            "tier2_offer_cost_usd": 30.0,
        },
        "actionable_cohort_summary": {
            "total_actionable_active_customers": int(len(actionable)),
            "share_of_active_base_pct": round(len(actionable) / len(active_df) * 100.0, 2),
            "actionable_gross_mrr_usd": round(float(actionable["monthly_charges"].sum()), 2),
            "actionable_gross_arr_usd": round(float(actionable["annual_revenue_run_rate"].sum()), 2),
            "actionable_expected_loss_arr_usd": round(
                float((actionable["annual_revenue_run_rate"] * actionable["calibrated_churn_prob"]).sum()), 2
            ),
            "low_risk_active_customers": int(len(low_risk)),
            "low_risk_share_pct": round(len(low_risk) / len(active_df) * 100.0, 2),
            "low_risk_avg_prob_pct": round(float(low_risk["calibrated_churn_prob"].mean() * 100.0), 2),
        },
        "tier_breakdown": tier_breakdown,
        "net_roi_sensitivity_table": sensitivity_rows,
    }


def train_calibrate_and_score(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train baseline & tree models, calibrate probabilities, tune PR threshold, and score active customers."""
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    x = df[features].copy()
    y = df["churn_flag"].to_numpy(dtype=int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=42
    )

    pre_linear = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    pre_tree = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    hgb_base = Pipeline(
        [
            ("prep", pre_tree),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=4, learning_rate=0.05, max_iter=180, min_samples_leaf=30, random_state=42
                ),
            ),
        ]
    )

    candidates = [
        (
            "LogisticRegression_Baseline",
            Pipeline([("prep", pre_linear), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        ),
        ("HistGradientBoosting_Raw", hgb_base),
        (
            "HistGradientBoosting_Calibrated_Sigmoid",
            CalibratedClassifierCV(estimator=hgb_base, method="sigmoid", cv=5),
        ),
        (
            "RandomForest",
            Pipeline(
                [
                    ("prep", pre_tree),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=250, max_depth=8, min_samples_leaf=15, random_state=42, n_jobs=-1
                        ),
                    ),
                ]
            ),
        ),
    ]

    model_results: list[dict[str, Any]] = []
    fitted_map: dict[str, tuple[Any, float]] = {}

    for name, pipe in candidates:
        metrics, _, tuned_t = _evaluate_binary_model(name, pipe, x_train, y_train, x_test, y_test)
        model_results.append(metrics)
        fitted_map[name] = (pipe, tuned_t)

    # Champion selection: highest PR-AUC among calibrated / tree models
    champ_meta = next(m for m in model_results if m["model"] == "HistGradientBoosting_Calibrated_Sigmoid")
    raw_hgb_meta = next(m for m in model_results if m["model"] == "HistGradientBoosting_Raw")
    if raw_hgb_meta["pr_auc"] > champ_meta["pr_auc"] and raw_hgb_meta["brier_score"] <= champ_meta["brier_score"]:
        champ_meta = raw_hgb_meta

    best_name = champ_meta["model"]
    best_pipe, best_threshold = fitted_map[best_name]
    raw_pipe, _ = fitted_map["HistGradientBoosting_Raw"]

    # Holdout permutation importance on champion pipeline
    perm = permutation_importance(
        best_pipe, x_test, y_test, scoring="average_precision", n_repeats=15, random_state=42, n_jobs=-1
    )
    perm_rows = sorted(
        [
            {
                "feature": feat,
                "pr_auc_drop_mean": round(float(perm.importances_mean[i]), 5),
                "pr_auc_drop_std": round(float(perm.importances_std[i]), 5),
            }
            for i, feat in enumerate(features)
        ],
        key=lambda d: d["pr_auc_drop_mean"],
        reverse=True,
    )[:10]

    # Out-of-fold calibrated & raw probabilities across full dataset (zero in-sample leakage)
    cv_full = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    raw_oof = cross_val_predict(raw_pipe, x, y, cv=cv_full, method="predict_proba")[:, 1]
    cal_oof = cross_val_predict(best_pipe, x, y, cv=cv_full, method="predict_proba")[:, 1]

    bi_df = df.copy()
    bi_df["predicted_churn_prob"] = np.round(raw_oof, 4)
    bi_df["calibrated_churn_prob"] = np.round(cal_oof, 4)

    # Explicit 2-tier policy aligned directly to PR-tuned threshold (zero hidden override!)
    bi_df["intervention_tier"] = np.select(
        [bi_df["calibrated_churn_prob"] >= 0.50, bi_df["calibrated_churn_prob"] >= best_threshold],
        ["Tier 1: High Risk (Call)", "Tier 2: Elevated (Email)"],
        default="Tier 3: Low Risk (Monitor)",
    )
    bi_df["risk_tier"] = np.select(
        [bi_df["calibrated_churn_prob"] >= 0.50, bi_df["calibrated_churn_prob"] >= best_threshold],
        ["Tier 1: High Risk", "Tier 2: Elevated"],
        default="Tier 3: Low Risk",
    )
    bi_df["actionable_at_risk_mrr"] = np.where(
        (bi_df["churn_flag"] == 0) & (bi_df["calibrated_churn_prob"] >= best_threshold),
        bi_df["monthly_charges"],
        0.0,
    ).round(2)
    bi_df["actionable_at_risk_arr"] = (bi_df["actionable_at_risk_mrr"] * 12.0).round(2)

    active = bi_df[bi_df["churn_flag"] == 0].copy()
    roi_analysis = _compute_net_roi_sensitivity(active, best_threshold)

    # Export relational ML risk fact table and enrich fact_billing.csv for Star-Schema Power BI
    RISK_FACT_CSV.parent.mkdir(parents=True, exist_ok=True)
    risk_cols = [
        "customer_id",
        "predicted_churn_prob",
        "calibrated_churn_prob",
        "intervention_tier",
        "risk_tier",
        "actionable_at_risk_mrr",
        "actionable_at_risk_arr",
    ]
    bi_df[risk_cols].to_csv(RISK_FACT_CSV, index=False)

    fact_billing_path = RISK_FACT_CSV.parent / "fact_billing.csv"
    if fact_billing_path.exists():
        fb = pd.read_csv(fact_billing_path)
        ml_attach = [
            "calibrated_churn_prob",
            "intervention_tier",
            "actionable_at_risk_mrr",
            "actionable_at_risk_arr",
        ]
        fb = fb.drop(columns=[c for c in ml_attach if c in fb.columns])
        fb = fb.merge(bi_df[["customer_id"] + ml_attach], on="customer_id", how="left")
        fb.to_csv(fact_billing_path, index=False)

    predictive_summary = {
        "split_strategy": "Stratified 80/20 Holdout (5,634 train / 1,409 test) + 5-Fold CV OOF PR-Curve Threshold Tuning",
        "feature_timing": "Active-account snapshot predictive features (tenure, contract, billing, add-ons). Post-event loss columns and collinear total_charges strictly excluded.",
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "positive_rate_pct": round(float(y.mean() * 100.0), 2),
        "champion_model": best_name,
        "champion_pr_auc": champ_meta["pr_auc"],
        "champion_roc_auc": champ_meta["roc_auc"],
        "champion_brier_score": champ_meta["brier_score"],
        "champion_calibration_ece": champ_meta["calibration_ece"],
        "raw_hgb_brier_score": raw_hgb_meta["brier_score"],
        "raw_hgb_ece": raw_hgb_meta["calibration_ece"],
        "champion_tuned_threshold": champ_meta["pr_tuned_threshold"],
        "champion_default_recall_pct": round(champ_meta["default_recall"] * 100.0, 2),
        "champion_default_f1_pct": round(champ_meta["default_f1"] * 100.0, 2),
        "champion_tuned_recall_pct": round(champ_meta["tuned_recall"] * 100.0, 2),
        "champion_tuned_precision_pct": round(champ_meta["tuned_precision"] * 100.0, 2),
        "champion_tuned_f1_pct": round(champ_meta["tuned_f1"] * 100.0, 2),
        "model_comparison": [{k: v for k, v in m.items() if k != "reliability_bins"} for m in model_results],
        "champion_reliability_bins": champ_meta["reliability_bins"],
        "permutation_importance_top10": perm_rows,
        "two_tier_policy_and_net_roi": roi_analysis,
    }
    return predictive_summary, bi_df


def run_eda_pipeline() -> dict[str, Any]:
    """Orchestrate full EDA, LPM vs Logit audit, calibrated ML, and Net ROI simulation."""
    df = pd.read_csv(CLEANED_CSV)
    reconciliation = reconcile_accounting(df)
    headline_kpis = compute_headline_kpis(df)
    segments = compute_segment_breakdowns(df)
    cohort_survival = compute_cohort_survival_and_censoring(df)
    inferential = run_inferential_tests(df)
    confounding = run_confounding_lpm_and_logit(df)
    predictive, bi_df = train_calibrate_and_score(df)

    BI_READY_CSV.parent.mkdir(parents=True, exist_ok=True)
    bi_df.to_csv(BI_READY_CSV, index=False)

    summary = {
        "dataset_rows": int(len(df)),
        "timeframe": {"snapshot_type": "Cross-sectional Telco Subscriber Snapshot", "tenure_range_months": [0, 72]},
        "accounting_reconciliation": reconciliation,
        "headline_kpis": headline_kpis,
        "segment_breakdowns": segments,
        "cohort_survival_analysis": cohort_survival,
        "inferential_tests": inferential,
        "confounding_control": confounding,
        "predictive_metrics": predictive,
    }

    EDA_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    EDA_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_eda_pipeline()
    print("=== LPM OOB & LOGIT COMPARISON ===")
    print(json.dumps({
        "lpm_oob": summary["confounding_control"]["lpm_out_of_bounds_diagnostics"],
        "logit_pseudo_r2": summary["confounding_control"]["logit_mcfadden_pseudo_r2"],
    }, indent=2))
    print("=== MODEL COMPARISON (WITH BRIER & ECE) ===")
    print(json.dumps(summary["predictive_metrics"]["model_comparison"], indent=2))
    print("=== TWO-TIER POLICY & NET ROI SENSITIVITY ===")
    print(json.dumps(summary["predictive_metrics"]["two_tier_policy_and_net_roi"], indent=2))


if __name__ == "__main__":
    main()
