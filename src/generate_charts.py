"""
Generate 6 Editorial, Publication-Grade (300 DPI) Analytics Charts into images/.

Design system:
  - FinTech Executive Palette (#064E3B forest, #059669 emerald, #E11D48 risk spotlight, #CBD5E1 muted baseline)
  - Storytelling with Data: action titles + subtitles, spotlight highlighting, direct labels, no top/right spines
  - Every analytical chart filename is explicitly defined here to guarantee reproducible assets.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_telco_churn"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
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
IMAGES_DIR = ROOT_DIR / "images"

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
        "axes.titlesize": 12.5,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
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
    out = IMAGES_DIR / "01_logo_vs_mrr_churn_pareto.png"
    kpi = summary["headline_kpis"]
    cross = summary["segment_breakdowns"]["by_contract_x_internet"][:6]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1, 1.55]})
    fig.patch.set_facecolor(BG_WHITE)

    labels = ["Logo Churn\n(Customers)", "MRR Churn\n(Monthly Revenue)"]
    vals = [kpi["logo_churn_rate_pct"], kpi["mrr_churn_rate_pct"]]
    bars = ax1.bar(labels, vals, width=0.52, color=[BAR_MUTED, RISK_RED], edgecolor="none")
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
            fontsize=9.4,
            fontweight="bold",
            color=RISK_RED if v > 28 else SLATE_DARK,
            parse_math=False,
        )
    ax1.set_xlabel(
        f"Churned ARPU: ${kpi['avg_monthly_charge_churned_usd']:.2f} vs Retained: ${kpi['avg_monthly_charge_retained_usd']:.2f} (+$13.18/mo)",
        fontsize=8.5,
        color=SLATE_MUTED,
        labelpad=10,
        parse_math=False,
    )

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
            fontsize=9.1,
            fontweight="bold" if is_top else "normal",
            color=RISK_RED if is_top else SLATE_DARK,
            parse_math=False,
        )

    fig.suptitle(
        "High-ARPU Month-to-Month Fiber Subscribers Drive $1.67M Annualized Revenue Leakage",
        fontsize=14.2,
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
    out = IMAGES_DIR / "02_cohort_survival_kaplan_meier.png"
    cohorts = summary["segment_breakdowns"]["by_tenure_cohort"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor(BG_WHITE)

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
            fontsize=9.4,
            fontweight="bold" if idx == 0 else "normal",
            color=RISK_RED if idx == 0 else SLATE_DARK,
        )

    fig.suptitle(
        "Early-Lifecycle Onboarding Cliff: 39.8% of All Churn Occurs Before Month 6",
        fontsize=14.2,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_03_lpm_vs_logit_audit(summary: dict[str, Any]) -> Path:
    """03_lpm_vs_logit_confounding_audit.png: Multivariate Logit AME vs HC3 LPM + VIF note."""
    out = IMAGES_DIR / "03_lpm_vs_logit_confounding_audit.png"
    cc = summary["confounding_control"]
    effects = cc["controlled_effects"]

    label_map = {
        "is_fiber_optic": "Fiber Optic Internet (vs DSL)",
        "is_electronic_check": "Electronic Check Payment",
        "is_paperless": "Paperless Billing",
        "senior_citizen": "Senior Citizen",
        "is_autopay": "Autopay (vs Mailed Check)",
        "monthly_charges": "MonthlyCharges (+$1, VIF=9.19)",
        "tenure_months": "Tenure (+1 Month)",
        "has_dependents": "Has Dependents",
        "has_tech_support": "Has Tech Support Add-on",
        "has_online_security": "Has Online Security Add-on",
        "is_one_year": "One-Year Contract (vs M2M)",
        "is_no_internet": "No Internet Service (vs DSL)",
        "is_two_year": "Two-Year Contract (vs M2M)",
    }

    rows = sorted(effects, key=lambda r: r["logit_ame_pp"])
    y_labels = [label_map.get(r["predictor"], r["predictor"]) for r in rows]
    y_pos = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    fig.patch.set_facecolor(BG_WHITE)
    ax.axvline(0, color=SLATE_DARK, linewidth=1.0, linestyle="--", alpha=0.8)

    for i, r in enumerate(rows):
        # LPM point (muted hollow square slightly offset down)
        ax.scatter([r["lpm_effect_pp"]], [i - 0.16], marker="s", s=38, facecolors="none", edgecolors=SLATE_MUTED, linewidths=1.3, label="HC3 LPM (15.3% OOB < 0)" if i == 0 else "")

        # Logit AME with 95% CI (bold colored circle slightly offset up)
        ame = r["logit_ame_pp"]
        lo = ame - r["logit_ame_ci_95_low_pp"]
        hi = r["logit_ame_ci_95_high_pp"] - ame
        col = SLATE_MUTED if r["logit_p_value"] >= 0.05 else (RISK_RED if ame > 0 else EMERALD)
        ax.errorbar(
            ame,
            i + 0.12,
            xerr=[[lo], [hi]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.1,
            capsize=3.5,
            markersize=6.8,
            label="Logit AME (95% CI, bounded [0,1])" if i == 0 else "",
        )
        offset = hi + 0.6 if ame >= 0 else -(lo + 0.6)
        ha = "left" if ame >= 0 else "right"
        ax.text(
            ame + offset,
            i + 0.12,
            f"{ame:+.2f} pp (OR {r['logit_odds_ratio']:.2f})",
            va="center",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            color=col,
            parse_math=False,
        )

    _clean_axes(ax, grid_axis="x")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.set_xlim(-32, 22)
    ax.set_xlabel("Controlled Marginal Effect on Churn Probability (Percentage Points)")
    ax.legend(loc="lower right", frameon=True, facecolor=BG_WHITE, edgecolor=GRID_LIGHT, fontsize=8.8)

    fig.suptitle(
        "Multivariate Logit (Pseudo-R² = 0.275) vs. HC3 LPM: Bounded Marginal Effects & Odds Ratios",
        fontweight="bold",
        color=FOREST,
        fontsize=12.6,
        y=0.97,
    )
    fig.text(
        0.5,
        0.015,
        "Note: LPM yields 1,075 negative predictions (15.3%), compressing Two-Year effect (-6.1 pp vs Logit -18.3 pp). MonthlyCharges VIF=9.19 (collinear with Fiber) requires A/B pricing tests.",
        ha="center",
        fontsize=8.3,
        color=SLATE_MUTED,
        parse_math=False,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_04_security_support_and_payment(summary: dict[str, Any]) -> Path:
    """04_security_support_and_payment_risk.png: Add-on stickiness & billing friction risk."""
    out = IMAGES_DIR / "04_security_support_and_payment_risk.png"
    bundles = [b for b in summary["segment_breakdowns"]["by_security_support_bundle"] if b["security_support_bundle"] != "No Internet"]
    order_b = ["Neither", "Support Only", "Security Only", "Both"]
    b_map = {b["security_support_bundle"]: b for b in bundles}
    bundles_ord = [b_map[k] for k in order_b]
    payments = summary["segment_breakdowns"]["by_payment_method"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.patch.set_facecolor(BG_WHITE)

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
            fontsize=9.1,
            fontweight="bold" if idx in (0, 3) else "normal",
            color=col,
        )

    p_sorted = sorted(payments, key=lambda x: x["churn_rate_pct"])
    p_labels = [p["payment_method"].replace(" (automatic)", "\n(Auto)") for p in p_sorted]
    p_rates = [p["churn_rate_pct"] for p in p_sorted]
    p_mrr = [p["churned_mrr_usd"] / 1000.0 for p in p_sorted]
    p_colors = [RISK_RED if "Electronic" in p["payment_method"] else BAR_MUTED for p in p_sorted]

    y_pos = np.arange(len(p_labels))
    ax2.barh(y_pos, p_rates, color=p_colors, height=0.58)
    _clean_axes(ax2, grid_axis="x")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(p_labels, fontsize=9.4)
    ax2.set_xlim(0, 63)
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
            fontsize=9.1,
            fontweight="bold" if is_ec else "normal",
            color=RISK_RED if is_ec else SLATE_DARK,
            parse_math=False,
        )

    fig.suptitle(
        "Actionable Retention Levers: Product Stickiness & Autopay Migration",
        fontsize=14.2,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_05_ml_pr_and_calibration(summary: dict[str, Any], df: pd.DataFrame) -> Path:
    """05_ml_pr_curve_and_calibration.png: PR-curve threshold tuning + Calibration Reliability Curve."""
    out = IMAGES_DIR / "05_ml_pr_curve_and_calibration.png"
    pred = summary["predictive_metrics"]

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

    hgb_base = Pipeline([("p", pre_tr), ("m", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=180, min_samples_leaf=30, random_state=42))])
    cal_hgb = CalibratedClassifierCV(estimator=hgb_base, method="sigmoid", cv=5)
    rf_pipe = Pipeline([("p", pre_tr), ("m", RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_leaf=15, random_state=42, n_jobs=-1))])
    lr_pipe = Pipeline([("p", pre_lin), ("m", LogisticRegression(max_iter=1000, random_state=42))])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.18, 1]})
    fig.patch.set_facecolor(BG_WHITE)

    probs_map: dict[str, np.ndarray] = {}
    for label, pipe, col, lw in [
        ("Calibrated HGB (Champion)", cal_hgb, FOREST, 2.8),
        ("Raw HGB", hgb_base, TEAL, 1.8),
        ("RandomForest", rf_pipe, AMBER, 1.6),
        ("LogisticRegression", lr_pipe, SLATE_MUTED, 1.5),
    ]:
        pipe.fit(x_train, y_train)
        probs = pipe.predict_proba(x_test)[:, 1]
        probs_map[label] = probs
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax1.plot(rec, prec, color=col, linewidth=lw, label=f"{label} (PR-AUC={ap:.3f})")

    champ_meta = next(m for m in pred["model_comparison"] if m["model"] == pred["champion_model"])
    ax1.scatter([champ_meta["default_recall"]], [champ_meta["default_precision"]], color=AMBER, s=90, zorder=6, edgecolor="white", linewidth=1.2)
    ax1.scatter([champ_meta["tuned_recall"]], [champ_meta["tuned_precision"]], color=RISK_RED, s=110, zorder=7, edgecolor="white", linewidth=1.4)

    ax1.annotate(
        f"Default 0.50\nRecall {champ_meta['default_recall']*100:.1f}%, F1 {champ_meta['default_f1']*100:.1f}%",
        xy=(champ_meta["default_recall"], champ_meta["default_precision"]),
        xytext=(0.18, 0.44),
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.3},
        fontsize=8.7,
        fontweight="bold",
        color=AMBER,
    )
    ax1.annotate(
        f"PR-Tuned ({champ_meta['pr_tuned_threshold']:.3f})\nRecall {champ_meta['tuned_recall']*100:.1f}%, F1 {champ_meta['tuned_f1']*100:.1f}%",
        xy=(champ_meta["tuned_recall"], champ_meta["tuned_precision"]),
        xytext=(0.56, 0.78),
        arrowprops={"arrowstyle": "->", "color": RISK_RED, "lw": 1.4},
        fontsize=8.9,
        fontweight="bold",
        color=RISK_RED,
    )
    ax1.axhline(y_test.mean(), color="#94A3B8", linestyle=":", linewidth=1.2, label=f"Baseline ({y_test.mean()*100:.1f}%)")
    _clean_axes(ax1, grid_axis="both")
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0.15, 1.02)
    ax1.set_xlabel("Recall (Churn Capture Rate)")
    ax1.set_ylabel("Precision")
    ax1.set_title("PR-Curve Tuning Lifts Recall +23.3 pp (49.7% → 73.0%)", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)
    ax1.legend(loc="lower left", frameon=True, facecolor=BG_WHITE, edgecolor=GRID_LIGHT, fontsize=8.1)

    # Panel B: Reliability / Calibration Curve (Raw vs Calibrated HGB)
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.3, label="Perfect Calibration")
    edges = np.linspace(0.0, 1.0, 11)
    for label, col, marker, ls in [
        ("Raw HGB", AMBER, "s", "--"),
        ("Calibrated HGB (Champion)", FOREST, "o", "-"),
    ]:
        p = probs_map[label]
        xs, ys = [], []
        for i in range(10):
            mask = (p >= edges[i]) & (p <= edges[i + 1] if i == 9 else p < edges[i + 1])
            if mask.sum() >= 5:
                xs.append(float(p[mask].mean()))
                ys.append(float(y_test[mask].mean()))
        brier_v = pred["champion_brier_score"] if "Calibrated" in label else pred["raw_hgb_brier_score"]
        ece_v = pred["champion_calibration_ece"] if "Calibrated" in label else pred["raw_hgb_ece"]
        ax2.plot(xs, ys, color=col, marker=marker, linestyle=ls, linewidth=2.3, markersize=6, label=f"{label} (Brier={brier_v:.4f}, ECE={ece_v:.4f})")

    _clean_axes(ax2, grid_axis="both")
    ax2.set_xlim(0, 0.95)
    ax2.set_ylim(0, 0.95)
    ax2.set_xlabel("Mean Predicted Churn Probability")
    ax2.set_ylabel("Observed Holdout Churn Rate")
    ax2.set_title("Sigmoid Calibration Cuts ECE 45% (0.0244 → 0.0135)", fontweight="bold", color=SLATE_DARK, loc="left", pad=12)
    ax2.legend(loc="upper left", frameon=True, facecolor=BG_WHITE, edgecolor=GRID_LIGHT, fontsize=8.3)

    fig.suptitle(
        "Calibrated HistGradientBoosting: 0.655 PR-AUC, 0.844 ROC-AUC & Well-Calibrated Risk Scores",
        fontsize=13.8,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def chart_06_two_tier_net_roi(summary: dict[str, Any]) -> Path:
    """06_two_tier_policy_net_roi.png: Explicit 2-tier policy + Net ROI after TP & FP costs."""
    out = IMAGES_DIR / "06_two_tier_policy_net_roi.png"
    roi_blk = summary["predictive_metrics"]["two_tier_policy_and_net_roi"]
    tiers = roi_blk["tier_breakdown"]
    act = roi_blk["actionable_cohort_summary"]
    sens = roi_blk["net_roi_sensitivity_table"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.patch.set_facecolor(BG_WHITE)

    # Panel A: Active Base Split by Explicit 2-Tier Policy (Aligned to PR-Tuned Cutoff 0.340)
    t_labels = [
        f"Tier 1: Call\n(p ≥ 0.50, n={tiers[0]['active_customers']:,})",
        f"Tier 2: Auto Email\n(0.34–0.50, n={tiers[1]['active_customers']:,})",
        f"Tier 3: Monitor\n(p < 0.34, n={act['low_risk_active_customers']:,})",
    ]
    exp_losses_k = [
        tiers[0]["expected_loss_arr_usd"] / 1000.0,
        tiers[1]["expected_loss_arr_usd"] / 1000.0,
        (act["low_risk_active_customers"] * 0.0),  # show gross ARR or expected loss cleanly
    ]
    # Better: plot Expected Annual Churn Loss ($K) for Tier 1 vs Tier 2 vs Gross ARR context
    t1_arr = tiers[0]["gross_arr_usd"] / 1000.0
    t2_arr = tiers[1]["gross_arr_usd"] / 1000.0
    t1_exp = tiers[0]["expected_loss_arr_usd"] / 1000.0
    t2_exp = tiers[1]["expected_loss_arr_usd"] / 1000.0

    x1 = np.arange(2)
    w = 0.34
    b_gross = ax1.bar(x1 - w / 2, [t1_arr, t2_arr], width=w, color=BAR_MUTED, label="Gross Active ARR ($K)")
    b_exp = ax1.bar(x1 + w / 2, [t1_exp, t2_exp], width=w, color=[RISK_RED, AMBER], label="Calibrated Expected ARR Loss ($K)")
    _clean_axes(ax1, grid_axis="y")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(t_labels[:2], fontsize=9.3)
    ax1.set_ylim(0, max(t1_arr, t2_arr) * 1.25)
    ax1.set_ylabel("Annualized Revenue ($ Thousands)")
    ax1.set_title("1,026 Actionable Accounts Hold $473.3K Expected Loss", fontweight="bold", color=SLATE_DARK, loc="left", pad=12, parse_math=False)
    ax1.legend(loc="upper right", frameon=True, facecolor=BG_WHITE, edgecolor=GRID_LIGHT, fontsize=8.4)

    for bar in b_gross:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 10, f"${h:,.1f}K", ha="center", va="bottom", fontsize=9, color=SLATE_DARK, parse_math=False)
    for idx, bar in enumerate(b_exp):
        h = bar.get_height()
        tp = tiers[idx]["expected_true_positives"]
        fp = tiers[idx]["expected_false_positives"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 10,
            f"${h:,.1f}K\n({tp:.0f} TP / {fp:.0f} FP)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=RISK_RED if idx == 0 else AMBER,
            parse_math=False,
        )
    ax1.set_xlabel(
        f"Tier 3 Low Risk ({act['low_risk_active_customers']:,} accounts, {act['low_risk_share_pct']:.1f}% of base) excluded from paid outreach",
        fontsize=8.3,
        color=SLATE_MUTED,
        labelpad=10,
    )

    # Panel B: Net ROI Sensitivity (Gross Saved vs Total Cost incl. FP Leakage vs Net ARR)
    sr_labels = [f"{r['save_rate_pct']}% Save" for r in sens]
    x2 = np.arange(len(sens))
    gross_k = [r["combined_gross_saved_arr_usd"] / 1000.0 for r in sens]
    cost_k = [r["combined_total_cost_usd"] / 1000.0 for r in sens]
    net_k = [r["combined_net_arr_usd"] / 1000.0 for r in sens]
    roi_pcts = [r["combined_net_roi_pct"] for r in sens]

    ax2.bar(x2 - 0.25, gross_k, width=0.25, color=BAR_MUTED, label="Gross Saved ARR")
    ax2.bar(x2, cost_k, width=0.25, color=RISK_RED, label="Total Cost (Outreach + TP/FP Offers)")
    bars_net = ax2.bar(x2 + 0.25, net_k, width=0.25, color=EMERALD, label="Net ARR Impact")
    _clean_axes(ax2, grid_axis="y")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sr_labels, fontsize=9.3)
    ax2.set_ylim(0, max(gross_k) * 1.28)
    ax2.set_ylabel("Annualized Dollars ($ Thousands)")
    ax2.set_title("Net ARR Recovery After Outreach & FP Cost: $27.3K–$94.6K", fontweight="bold", color=SLATE_DARK, loc="left", pad=12, parse_math=False)
    ax2.legend(loc="upper left", frameon=True, facecolor=BG_WHITE, edgecolor=GRID_LIGHT, fontsize=8.2)

    for idx, (bar, nk, rp) in enumerate(zip(bars_net, net_k, roi_pcts)):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            nk + 2.2,
            f"${nk:,.1f}K\n({rp:.0f}% ROI)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=FOREST,
            parse_math=False,
        )
    ax2.set_xlabel(
        "Costs: Tier 1 ($20 call + $60 offer), Tier 2 ($3 email + $30 offer), 30% FP offer redemption leakage ($6.2K)",
        fontsize=8.1,
        color=SLATE_MUTED,
        labelpad=10,
        parse_math=False,
    )

    fig.suptitle(
        "2-Tier PR-Aligned Retention Policy Delivers 136%–398% Net ROI After Outreach & FP Leakage",
        fontsize=13.8,
        fontweight="bold",
        color=FOREST,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def generate_all_charts() -> list[str]:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    df = pd.read_csv(BI_READY_CSV)

    paths = [
        chart_01_logo_vs_mrr_pareto(summary),
        chart_02_cohort_survival_km(summary, df),
        chart_03_lpm_vs_logit_audit(summary),
        chart_04_security_support_and_payment(summary),
        chart_05_ml_pr_and_calibration(summary, df),
        chart_06_two_tier_net_roi(summary),
    ]
    return [str(p.relative_to(ROOT_DIR)).replace("\\", "/") for p in paths]


if __name__ == "__main__":
    created = generate_all_charts()
    print(json.dumps({"charts_created": len(created), "files": created}, indent=2))
