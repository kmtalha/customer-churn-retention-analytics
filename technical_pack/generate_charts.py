"""
Generate 6 Editorial, Publication-Grade (300 DPI) Analytics Charts.

Design system:
  - FinTech Executive Palette (#064E3B forest, #059669 emerald, #E11D48 risk spotlight, #CBD5E1 muted baseline)
  - Storytelling with Data: action titles + subtitles, spotlight highlighting, direct labels, no top/right spines
  - Every chart filename is explicitly defined here to guarantee reproducible chart assets.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

# Prevent matplotlib font-cache permission issues in restricted sandboxes
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_telco_churn"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
SUMMARY_JSON = ROOT_DIR / "analysis" / "state" / "03_eda_summary.json"
BI_READY_CSV = ROOT_DIR / "analysis" / "telco_churn_bi_ready.csv"
CHARTS_DIR = ROOT_DIR / "analysis" / "charts"

# FinTech Executive Palette
FOREST = "#064E3B"
EMERALD = "#059669"
TEAL = "#0D9488"
RISK_RED = "#E11D48"
AMBER = "#D97706"
SLATE_DARK = "#0F172A"
SLATE_MUTED = "#64748B"
BAR_MUTED = "#CBD5E1"
BG_WHITE = "#FFFFFF"
GRID_LIGHT = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": GRID_LIGHT,
        "axes.facecolor": BG_WHITE,
        "figure.facecolor": BG_WHITE,
        "axes.titlesize": 13,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    }
)


def _clean_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.6, color=GRID_LIGHT)
        ax.set_axisbelow(True)


def chart_01_logo_vs_mrr_pareto(summary: dict[str, Any]) -> Path:
    """01_logo_vs_mrr_churn_pareto.png: Revenue churn outpaces logo churn + Pareto concentration."""
    out = CHARTS_DIR / "01_logo_vs_mrr_churn_pareto.png"
    kpi = summary["headline_kpis"]
    cross = summary["segment_breakdowns"]["by_contract_x_internet"][:6]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1, 1.55]})
    fig.patch.set_facecolor(BG_WHITE)

    # Panel A: Logo Churn vs MRR Churn
    labels = ["Logo Churn\n(Customers)", "MRR Churn\n(Monthly Revenue)"]
    vals = [kpi["logo_churn_rate_pct"], kpi["mrr_churn_rate_pct"]]
    colors = [BAR_MUTED, RISK_RED]
    bars = ax1.bar(labels, vals, width=0.52, color=colors, edgecolor="none")
    _clean_axes(ax1, grid_axis="y")
    ax1.set_ylim(0, 38)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_title("MRR Churn Exceeds Logo Churn by +3.96 pp", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)

    for bar, v, note in zip(
        bars,
        vals,
        [f"{kpi['churned_customers']:,} / {kpi['total_customers']:,}", f"${kpi['churned_mrr_usd']:,.0f}/mo lost"],
    ):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.8,
            f"{v:.2f}%\n({note})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=RISK_RED if v > 28 else SLATE_DARK,
        )
    ax1.set_xlabel(
        f"Churned ARPU: ${kpi['avg_monthly_charge_churned_usd']:.2f} vs Retained: ${kpi['avg_monthly_charge_retained_usd']:.2f} (+$13.18/mo)",
        fontsize=8.6,
        color=SLATE_MUTED,
        labelpad=10,
    )

    # Panel B: Top 6 Contract x Internet segments by Churned MRR
    seg_labels = [r["contract_x_internet"].replace(" | ", "\n") for r in cross][::-1]
    seg_mrr = [r["churned_mrr_usd"] / 1000.0 for r in cross][::-1]
    seg_share = [r["share_of_churned_mrr_pct"] for r in cross][::-1]
    seg_colors = [RISK_RED if i == len(seg_labels) - 1 else BAR_MUTED for i in range(len(seg_labels))]

    y_pos = np.arange(len(seg_labels))
    ax2.barh(y_pos, seg_mrr, color=seg_colors, height=0.62)
    _clean_axes(ax2, grid_axis="x")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(seg_labels, fontsize=9)
    ax2.set_xlabel("Churned Monthly Recurring Revenue ($ Thousands)")
    ax2.set_xlim(0, 128)
    ax2.set_title("Month-to-Month Fiber Drives 72.2% of All MRR Loss", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)

    for idx, (mrr_k, sh) in enumerate(zip(seg_mrr, seg_share)):
        is_top = idx == len(seg_labels) - 1
        ax2.text(
            mrr_k + 1.5,
            idx,
            f"${mrr_k:,.1f}K ({sh:.1f}%)",
            va="center",
            fontsize=9.2,
            fontweight="bold" if is_top else "normal",
            color=RISK_RED if is_top else SLATE_DARK,
        )

    fig.suptitle(
        "High-ARPU Month-to-Month Fiber Subscribers Drive $1.67M Annualized Revenue Leakage",
        fontsize=14.5,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_02_cohort_survival_km(summary: dict[str, Any], df: pd.DataFrame) -> Path:
    """02_cohort_survival_kaplan_meier.png: Kaplan-Meier survival curves + tenure cohort churn cliff."""
    out = CHARTS_DIR / "02_cohort_survival_kaplan_meier.png"
    cohorts = summary["segment_breakdowns"]["by_tenure_cohort"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor(BG_WHITE)

    # Panel A: Full 0-72m Kaplan-Meier survival curves by contract type
    palette_map = {
        "Two year": (FOREST, 2.6, "-"),
        "One year": (TEAL, 2.4, "--"),
        "Month-to-month": (RISK_RED, 3.0, "-"),
    }
    for ctype, (col, lw, ls) in palette_map.items():
        sub = df[df["contract_type"] == ctype]
        months = list(range(0, 73))
        surv = 1.0
        vals = [100.0]
        for t in range(1, 73):
            at_risk = int((sub["tenure_months"] >= t).sum())
            events = int(((sub["tenure_months"] == t) & (sub["churn_flag"] == 1)).sum())
            if at_risk > 0:
                surv *= 1.0 - (events / at_risk)
            vals.append(surv * 100.0)
        ax1.step(months, vals, where="post", color=col, linewidth=lw, linestyle=ls, label=ctype)

    # Direct end/milestone annotations
    ax1.annotate("Two-year: 93.6% at 72m", xy=(72, 93.57), xytext=(44, 102.2), fontsize=9, fontweight="bold", color=FOREST)
    ax1.annotate("One-year: 83.2% at 60m", xy=(60, 83.18), xytext=(36, 78.0), fontsize=9, fontweight="bold", color=TEAL)
    ax1.annotate(
        "Month-to-month drops to\n70.3% (12m) & 49.1% (36m)",
        xy=(12, 70.31),
        xytext=(15, 42.0),
        arrowprops={"arrowstyle": "->", "color": RISK_RED, "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color=RISK_RED,
    )
    _clean_axes(ax1, grid_axis="both")
    ax1.set_xlim(0, 73)
    ax1.set_ylim(0, 109)
    ax1.set_xlabel("Customer Tenure (Months)")
    ax1.set_ylabel("Kaplan-Meier Empirical Survival (%)")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_title("Empirical Survival by Contract Type (Months 0–72)", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)

    # Panel B: Tenure Cohort Churn Rate bars
    c_labels = [c["tenure_cohort"] for c in cohorts]
    c_rates = [c["churn_rate_pct"] for c in cohorts]
    c_colors = [RISK_RED if i == 0 else (AMBER if i == 1 else BAR_MUTED) for i in range(len(c_labels))]

    bars = ax2.bar(c_labels, c_rates, color=c_colors, width=0.58)
    _clean_axes(ax2, grid_axis="y")
    ax2.set_ylim(0, 64)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xlabel("Tenure Cohort")
    ax2.set_ylabel("Logo Churn Rate (%)")
    ax2.set_title("0–6m Cohort: 52.9% Churn (35.9% Lost MRR)", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)

    for idx, (bar, rate) in enumerate(zip(bars, c_rates)):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 1.2,
            f"{rate:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold" if idx == 0 else "normal",
            color=RISK_RED if idx == 0 else SLATE_DARK,
        )

    fig.suptitle(
        "Early-Lifecycle Onboarding Cliff: 39.8% of All Churn Occurs Before Month 6",
        fontsize=14.5,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_03_hc3_confounding_drivers(summary: dict[str, Any]) -> Path:
    """03_hc3_confounding_drivers.png: HC3 Multivariate Controlled Effects with 95% CIs."""
    out = CHARTS_DIR / "03_hc3_confounding_drivers.png"
    effects = summary["confounding_control"]["controlled_effects"]

    label_map = {
        "is_fiber_optic": "Fiber Optic Internet (vs DSL)",
        "is_electronic_check": "Electronic Check Payment",
        "is_paperless": "Paperless Billing",
        "senior_citizen": "Senior Citizen",
        "is_autopay": "Autopay (vs Mailed Check)",
        "monthly_charges": "MonthlyCharges (+$1, VIF=9.19, n.s.)",
        "tenure_months": "Tenure (+1 Month)",
        "has_dependents": "Has Dependents",
        "is_two_year": "Two-Year Contract (vs M2M)",
        "has_tech_support": "Has Tech Support Add-on",
        "has_online_security": "Has Online Security Add-on",
        "is_one_year": "One-Year Contract (vs M2M)",
        "is_no_internet": "No Internet Service (vs DSL)",
    }

    rows = sorted(effects, key=lambda r: r["effect_pp_per_unit"])
    y_labels = [label_map.get(r["predictor"], r["predictor"]) for r in rows]
    est = [r["effect_pp_per_unit"] for r in rows]
    lo = [r["effect_pp_per_unit"] - r["ci_95_low_pp"] for r in rows]
    hi = [r["ci_95_high_pp"] - r["effect_pp_per_unit"] for r in rows]
    pvals = [r["p_value"] for r in rows]

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    fig.patch.set_facecolor(BG_WHITE)
    y_pos = np.arange(len(rows))

    ax.axvline(0, color=SLATE_DARK, linewidth=1.1, linestyle="--", alpha=0.8)
    for i, (e, l_err, h_err, pv) in enumerate(zip(est, lo, hi, pvals)):
        if pv >= 0.05:
            col = SLATE_MUTED
        elif e > 0:
            col = RISK_RED
        else:
            col = EMERALD
        ax.errorbar(
            e,
            i,
            xerr=[[l_err], [h_err]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.2,
            capsize=4,
            markersize=7.5,
        )
        offset = h_err + 0.55 if e >= 0 else -(l_err + 0.55)
        ha = "left" if e >= 0 else "right"
        sig_str = " (n.s.)" if pv >= 0.05 else ""
        ax.text(e + offset, i, f"{e:+.2f} pp{sig_str}", va="center", ha=ha, fontsize=9, fontweight="bold", color=col)

    _clean_axes(ax, grid_axis="x")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.8)
    ax.set_xlim(-22, 22)
    ax.set_xlabel("Controlled Effect on Churn Probability (Percentage Points, 95% HC3 Robust CI)")
    fig.suptitle(
        "Confounding Check (HC3 OLS, R² = 0.274): Fiber Optic & E-Check Drive Churn; Price Alone Is Confounded",
        fontweight="bold",
        color=FOREST,
        fontsize=12.2,
        y=0.97,
    )
    fig.text(
        0.5,
        0.015,
        "Red = significant churn risk driver (p < 0.05)  |  Emerald = retention protector  |  Gray = not significant after controls (MonthlyCharges p = 0.133, VIF = 9.19)",
        ha="center",
        fontsize=8.6,
        color=SLATE_MUTED,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_04_security_support_and_payment(summary: dict[str, Any]) -> Path:
    """04_security_support_and_payment_risk.png: Add-on stickiness & billing friction risk."""
    out = CHARTS_DIR / "04_security_support_and_payment_risk.png"
    bundles = [b for b in summary["segment_breakdowns"]["by_security_support_bundle"] if b["security_support_bundle"] != "No Internet"]
    order_b = ["Neither", "Support Only", "Security Only", "Both"]
    b_map = {b["security_support_bundle"]: b for b in bundles}
    bundles_ord = [b_map[k] for k in order_b]

    payments = summary["segment_breakdowns"]["by_payment_method"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.patch.set_facecolor(BG_WHITE)

    # Panel A: Security & TechSupport Bundle
    b_labels = [b["security_support_bundle"] for b in bundles_ord]
    b_rates = [b["churn_rate_pct"] for b in bundles_ord]
    b_colors = [RISK_RED, BAR_MUTED, BAR_MUTED, EMERALD]
    bars1 = ax1.bar(b_labels, b_rates, color=b_colors, width=0.55)
    _clean_axes(ax1, grid_axis="y")
    ax1.set_ylim(0, 59)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_ylabel("Churn Rate (%)")
    ax1.set_title("Bundling Security + Tech Support Cuts Churn by 40.0 pp", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)

    for idx, (bar, r, b) in enumerate(zip(bars1, b_rates, bundles_ord)):
        col = RISK_RED if idx == 0 else (EMERALD if idx == 3 else SLATE_DARK)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            r + 1.2,
            f"{r:.1f}%\n(n={b['customers']:,})",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold" if idx in (0, 3) else "normal",
            color=col,
        )

    # Panel B: Payment Method
    p_sorted = sorted(payments, key=lambda x: x["churn_rate_pct"])
    p_labels = [p["payment_method"].replace(" (automatic)", "\n(Auto)") for p in p_sorted]
    p_rates = [p["churn_rate_pct"] for p in p_sorted]
    p_mrr = [p["churned_mrr_usd"] / 1000.0 for p in p_sorted]
    p_colors = [RISK_RED if "Electronic" in p["payment_method"] else BAR_MUTED for p in p_sorted]

    y_pos = np.arange(len(p_labels))
    ax2.barh(y_pos, p_rates, color=p_colors, height=0.58)
    _clean_axes(ax2, grid_axis="x")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(p_labels, fontsize=9.5)
    ax2.set_xlim(0, 62)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xlabel("Logo Churn Rate (%)")
    ax2.set_title("Electronic Check Accounts for 60.6% of All Churned MRR", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)

    for idx, (r, m_k) in enumerate(zip(p_rates, p_mrr)):
        is_ec = idx == len(p_rates) - 1
        ax2.text(
            r + 1.0,
            idx,
            f"{r:.1f}%  (${m_k:,.1f}K/mo lost)",
            va="center",
            fontsize=9.2,
            fontweight="bold" if is_ec else "normal",
            color=RISK_RED if is_ec else SLATE_DARK,
        )

    fig.suptitle(
        "Actionable Retention Levers: Product Stickiness & Autopay Migration",
        fontsize=14.5,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_05_ml_pr_curve_and_importance(summary: dict[str, Any], df: pd.DataFrame) -> Path:
    """05_ml_pr_curve_threshold_tuning.png: PR-curve threshold tuning + permutation importance."""
    out = CHARTS_DIR / "05_ml_pr_curve_threshold_tuning.png"
    pred = summary["predictive_metrics"]
    perm_top = pred["permutation_importance_top10"][:8]

    num_cols = ["tenure_months", "monthly_charges", "addon_count", "senior_citizen", "is_autopay"]
    cat_cols = [
        "contract_type", "internet_service", "payment_method", "online_security", "tech_support",
        "online_backup", "device_protection", "streaming_tv", "streaming_movies",
        "paperless_billing", "partner", "dependents", "multiple_lines", "phone_service", "gender",
    ]
    x = df[num_cols + cat_cols].copy()
    y = df["churn_flag"].to_numpy(dtype=int)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, stratify=y, random_state=42)

    pre_lin = ColumnTransformer([("n", StandardScaler(), num_cols), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)])
    pre_tr = ColumnTransformer([("n", "passthrough", num_cols), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)])

    models = [
        ("HistGradientBoosting", Pipeline([("p", pre_tr), ("m", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=180, min_samples_leaf=30, random_state=42))]), FOREST, 2.8),
        ("RandomForest", Pipeline([("p", pre_tr), ("m", RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_leaf=15, random_state=42, n_jobs=-1))]), TEAL, 1.9),
        ("LogisticRegression", Pipeline([("p", pre_lin), ("m", LogisticRegression(max_iter=1000, C=1.0, random_state=42))]), SLATE_MUTED, 1.8),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.patch.set_facecolor(BG_WHITE)

    for label, pipe, col, lw in models:
        pipe.fit(x_train, y_train)
        probs = pipe.predict_proba(x_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax1.plot(rec, prec, color=col, linewidth=lw, label=f"{label} (PR-AUC = {ap:.3f})")

    # Mark default 0.50 vs PR-tuned 0.3452 on champion HGB
    hgb_meta = next(m for m in pred["model_comparison"] if m["model"] == "HistGradientBoosting")
    ax1.scatter([hgb_meta["default_recall"]], [hgb_meta["default_precision"]], color=AMBER, s=90, zorder=6, edgecolor="white", linewidth=1.2)
    ax1.scatter([hgb_meta["tuned_recall"]], [hgb_meta["tuned_precision"]], color=RISK_RED, s=110, zorder=7, edgecolor="white", linewidth=1.4)

    ax1.annotate(
        f"Default 0.50\nRecall {hgb_meta['default_recall']*100:.1f}%, F1 {hgb_meta['default_f1']*100:.1f}%",
        xy=(hgb_meta["default_recall"], hgb_meta["default_precision"]),
        xytext=(0.24, 0.45),
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.3},
        fontsize=8.8,
        fontweight="bold",
        color=AMBER,
    )
    ax1.annotate(
        f"PR-Tuned ({hgb_meta['pr_tuned_threshold']:.3f})\nRecall {hgb_meta['tuned_recall']*100:.1f}%, F1 {hgb_meta['tuned_f1']*100:.1f}%",
        xy=(hgb_meta["tuned_recall"], hgb_meta["tuned_precision"]),
        xytext=(0.56, 0.78),
        arrowprops={"arrowstyle": "->", "color": RISK_RED, "lw": 1.4},
        fontsize=9,
        fontweight="bold",
        color=RISK_RED,
    )
    ax1.axhline(y_test.mean(), color="#94A3B8", linestyle=":", linewidth=1.2, label=f"No-Skill Baseline ({y_test.mean()*100:.1f}%)")
    _clean_axes(ax1, grid_axis="both")
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0.15, 1.02)
    ax1.set_xlabel("Recall (Churn Capture Rate)")
    ax1.set_ylabel("Precision")
    ax1.set_title("PR-Curve Tuning Lifts Churn Recall +17.7 pp (52.7% → 70.3%)", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)
    ax1.legend(loc="lower left", frameon=True, facecolor=BG_WHITE, edgecolor=GRID_LIGHT, fontsize=8.5)

    # Panel B: Permutation Importance (PR-AUC Drop)
    f_labels = [r["feature"].replace("_", " ").title() for r in perm_top][::-1]
    f_vals = [r["pr_auc_drop_mean"] for r in perm_top][::-1]
    f_cols = [FOREST if i >= len(f_labels) - 2 else BAR_MUTED for i in range(len(f_labels))]
    y_pos = np.arange(len(f_labels))
    ax2.barh(y_pos, f_vals, color=f_cols, height=0.6)
    _clean_axes(ax2, grid_axis="x")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(f_labels, fontsize=9.5)
    ax2.set_xlim(0, max(f_vals) * 1.25)
    ax2.set_xlabel("Mean PR-AUC Drop on Holdout Test Set")
    ax2.set_title("Top Drivers (Holdout Permutation Importance)", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)
    for idx, val in enumerate(f_vals):
        ax2.text(
            val + 0.003,
            idx,
            f"{val:.4f}",
            va="center",
            fontsize=9,
            fontweight="bold" if idx >= len(f_labels) - 2 else "normal",
            color=FOREST if idx >= len(f_labels) - 2 else SLATE_DARK,
        )

    fig.suptitle(
        "Champion HistGradientBoosting Delivers 0.656 PR-AUC, 0.842 ROC-AUC & 2.94× Top-Decile Lift",
        fontsize=14.2,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_06_active_risk_and_roi(summary: dict[str, Any]) -> Path:
    """06_active_revenue_at_risk_roi.png: Active customer risk tiers + Retention ROI scenarios."""
    out = CHARTS_DIR / "06_active_revenue_at_risk_roi.png"
    pred = summary["predictive_metrics"]
    tiers = pred["active_customer_risk_tiers"]
    rois = pred["retention_roi_scenarios"]
    exp = pred["active_high_risk_exposure"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.patch.set_facecolor(BG_WHITE)

    # Panel A: Active ARR by Risk Tier
    t_labels = [f"{t['risk_tier']}\n(n={t['active_customers']:,})" for t in tiers]
    t_arr_k = [t["active_arr_usd"] / 1000.0 for t in tiers]
    t_prob = [t["avg_predicted_prob_pct"] for t in tiers]
    t_cols = [RISK_RED, AMBER, EMERALD]

    bars1 = ax1.bar(t_labels, t_arr_k, color=t_cols, width=0.55)
    _clean_axes(ax1, grid_axis="y")
    ax1.set_ylim(0, max(t_arr_k) * 1.24)
    ax1.set_ylabel("Active Annualized Revenue Run-Rate ($ Thousands)")
    ax1.set_title("530 Active High-Risk Accounts Hold $488.4K Gross ARR", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)

    for idx, (bar, arr_k, prob) in enumerate(zip(bars1, t_arr_k, t_prob)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            arr_k + 45,
            f"${arr_k:,.1f}K\n(Avg Risk: {prob:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold" if idx == 0 else "normal",
            color=t_cols[idx],
        )

    # Panel B: Retention ROI Simulation on Probability-Weighted Expected Loss ($310.9K)
    r_labels = [r["scenario"].replace(" (", "\n(") for r in rois]
    r_arr_k = [r["arr_saved_usd"] / 1000.0 for r in rois]
    r_mrr = [r["mrr_saved_usd"] for r in rois]
    r_cols = [BAR_MUTED, EMERALD, FOREST]

    bars2 = ax2.bar(r_labels, r_arr_k, color=r_cols, width=0.52)
    _clean_axes(ax2, grid_axis="y")
    ax2.set_ylim(0, max(r_arr_k) * 1.28)
    ax2.set_ylabel("Annualized Revenue Saved ($ Thousands)")
    ax2.set_title(
        "Targeted Save Campaigns Recover $46.6K–$77.7K ARR",
        fontweight="bold",
        color=SLATE_DARK,
        loc="left",
        pad=12,
        parse_math=False,
    )
    for idx, (bar, arr_k, mrr) in enumerate(zip(bars2, r_arr_k, r_mrr)):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            arr_k + 1.8,
            f"${arr_k:,.1f}K / yr\n(${mrr:,.0f} / mo)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=FOREST if idx >= 1 else SLATE_DARK,
            parse_math=False,
        )
    ax2.set_xlabel(
        f"Applied to probability-weighted expected loss of ${exp['probability_weighted_arr_at_risk_usd']:,.0f}/yr (530 High-Risk accounts)",
        fontsize=8.3,
        color=SLATE_MUTED,
        labelpad=10,
        parse_math=False,
    )

    fig.suptitle(
        "Proactive CRM Prioritization: Turning ML Churn Scores into Measurable ARR Recovery",
        fontsize=14.2,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def generate_all_charts() -> list[str]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    df = pd.read_csv(BI_READY_CSV)

    paths = [
        chart_01_logo_vs_mrr_pareto(summary),
        chart_02_cohort_survival_km(summary, df),
        chart_03_hc3_confounding_drivers(summary),
        chart_04_security_support_and_payment(summary),
        chart_05_ml_pr_curve_and_importance(summary, df),
        chart_06_active_risk_and_roi(summary),
    ]
    return [str(p.relative_to(ROOT_DIR)).replace("\\", "/") for p in paths]


if __name__ == "__main__":
    created = generate_all_charts()
    print(json.dumps({"charts_created": len(created), "files": created}, indent=2))
