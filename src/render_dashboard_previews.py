"""
Render pixel-aligned previews of the 3 Power BI Desktop (.pbip) pages onto the
actual 2x Retina (2560x1440) FinTech SaaS canvas wallpapers using verified data.

Outputs:
  - images/dashboard_page1_overview.png
  - images/dashboard_page2_cohort.png
  - images/dashboard_page3_ml_risk.png
"""
from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_telco_pbi"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
SUMMARY_JSON = ROOT_DIR / "analysis" / "state" / "03_eda_summary.json"
BI_READY_CSV = ROOT_DIR / "analysis" / "telco_churn_bi_ready.csv"
REG_DIR = (
    ROOT_DIR
    / "analysis"
    / "powerbi"
    / "TelcoRetain_Churn_Analytics.Report"
    / "StaticResources"
    / "RegisteredResources"
)
IMAGES_DIR = ROOT_DIR / "images"

FOREST = "#064E3B"
EMERALD = "#059669"
TEAL = "#0D9488"
BLUE = "#0284C7"
AMBER = "#D97706"
RISK_RED = "#E11D48"
SLATE_DARK = "#0F172A"
SLATE_MUTED = "#64748B"
GRID = "#E2E8F0"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _fig_to_pil(fig: plt.Figure, target_w: int, target_h: int) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    return im.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _paste_chart(base: Image.Image, fig: plt.Figure, x: int, y: int, w: int, h: int) -> None:
    """Paste matplotlib figure into 1280x720 logical coordinates on 2560x1440 Retina canvas."""
    chart_im = _fig_to_pil(fig, w * 2, h * 2)
    base.paste(chart_im, (x * 2, y * 2), chart_im)


def _draw_kpi_card(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, val: str, label: str, accent: str) -> None:
    f_val = _load_font(44, bold=True)
    f_lbl = _load_font(22, bold=False)
    cx = (x + w // 2 - 14) * 2
    cy_val = (y + 22) * 2
    cy_lbl = (y + 62) * 2
    draw.text((cx, cy_val), val, fill=accent, font=f_val, anchor="mt")
    draw.text((cx, cy_lbl), label, fill=SLATE_MUTED, font=f_lbl, anchor="mt")


def _draw_table(base: Image.Image, x: int, y: int, w: int, h: int, title: str, headers: list[str], rows: list[list[str]]) -> None:
    fig, ax = plt.subplots(figsize=(w / 90.0, h / 90.0), facecolor="white")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=FOREST, pad=8)
    tbl = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.8)
    tbl.scale(1.0, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#E2E8F0")
        if r == 0:
            cell.set_facecolor(FOREST)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 0 else "white")
            cell.set_text_props(color=SLATE_DARK, weight="bold" if c == 0 else "normal")
    fig.tight_layout(pad=0.6)
    _paste_chart(base, fig, x, y, w, h)


def render_page_1(summary: dict[str, Any]) -> Path:
    bg = Image.open(REG_DIR / "bg_page_0.png").convert("RGBA")
    draw = ImageDraw.Draw(bg)
    kpi = summary["headline_kpis"]
    act = summary["predictive_metrics"]["two_tier_policy_and_net_roi"]["actionable_cohort_summary"]

    _draw_kpi_card(draw, 222, 102, 194, 90, f"${kpi['total_mrr_usd']/1000:.1f}K", "Total MRR ($)", FOREST)
    _draw_kpi_card(draw, 486, 102, 194, 90, f"{kpi['mrr_churn_rate_pct']:.1f}%", "MRR Churn Rate", RISK_RED)
    _draw_kpi_card(draw, 750, 102, 194, 90, f"${kpi['churned_arr_usd']/1e6:.2f}M", "Churned ARR ($)", RISK_RED)
    _draw_kpi_card(draw, 1014, 102, 194, 90, f"${act['actionable_gross_arr_usd']/1000:.1f}K", "Actionable At-Risk ARR", EMERALD)

    # Combo chart: Churned MRR & Logo Churn Rate by Tenure Cohort
    cohorts = summary["segment_breakdowns"]["by_tenure_cohort"]
    fig, ax1 = plt.subplots(figsize=(5.6, 3.8), facecolor="white")
    x = np.arange(len(cohorts))
    lbls = [c["tenure_cohort"] for c in cohorts]
    mrr_k = [c["churned_mrr_usd"] / 1000.0 for c in cohorts]
    rates = [c["churn_rate_pct"] for c in cohorts]
    ax1.bar(x, mrr_k, width=0.55, color=EMERALD, alpha=0.88, label="Churned MRR ($K)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=9)
    ax1.set_ylabel("Churned MRR ($K)", color=FOREST, fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax2 = ax1.twinx()
    ax2.plot(x, rates, color=RISK_RED, marker="o", linewidth=2.4, label="Logo Churn %")
    ax2.set_ylabel("Logo Churn %", color=RISK_RED, fontsize=9)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.spines["top"].set_visible(False)
    ax1.set_title("Churned MRR ($) & Logo Churn Rate by Tenure Cohort", loc="left", fontsize=10.5, fontweight="bold", color=FOREST, pad=10)
    fig.tight_layout()
    _paste_chart(bg, fig, 224, 222, 488, 338)

    # Bar chart: Churned ARR by Payment Method
    pays = sorted(summary["segment_breakdowns"]["by_payment_method"], key=lambda r: r["churned_arr_usd"])
    fig, ax = plt.subplots(figsize=(5.6, 3.8), facecolor="white")
    y_p = np.arange(len(pays))
    p_lbls = [p["payment_method"].replace(" (automatic)", "\n(Auto)") for p in pays]
    p_arr = [p["churned_arr_usd"] / 1000.0 for p in pays]
    cols = [RISK_RED if "Electronic" in p["payment_method"] else "#94A3B8" for p in pays]
    ax.barh(y_p, p_arr, color=cols, height=0.55)
    ax.set_yticks(y_p)
    ax.set_yticklabels(p_lbls, fontsize=8.8)
    ax.set_xlim(0, max(p_arr) * 1.25)
    ax.set_xlabel("Churned ARR ($K)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for idx, v in enumerate(p_arr):
        ax.text(v + 15, idx, f"${v:,.0f}K", va="center", fontsize=8.8, fontweight="bold", color=cols[idx], parse_math=False)
    ax.set_title("Churned ARR ($) by Payment Method", loc="left", fontsize=10.5, fontweight="bold", color=FOREST, pad=10)
    fig.tight_layout()
    _paste_chart(bg, fig, 752, 222, 488, 338)

    # Bottom horizontal slicer pills
    f_hdr = _load_font(22, bold=True)
    f_pill = _load_font(22, bold=True)
    draw.text((236 * 2, 604 * 2), "Filter by Contract Type", fill=FOREST, font=f_hdr)
    pills = [("All Contracts", FOREST, "white"), ("Month-to-month", "#ECFDF5", FOREST), ("One year", "#F8FAFC", SLATE_DARK), ("Two year", "#F8FAFC", SLATE_DARK)]
    px = 236 * 2
    py = 636 * 2
    for txt, fill_c, txt_c in pills:
        pw = 340
        ph = 68
        draw.rounded_rectangle([px, py, px + pw, py + ph], radius=16, fill=fill_c, outline="#CBD5E1", width=2)
        draw.text((px + pw // 2, py + ph // 2), txt, fill=txt_c, font=f_pill, anchor="mm")
        px += pw + 36

    out = IMAGES_DIR / "dashboard_page1_overview.png"
    bg.convert("RGB").save(out, quality=95)
    return out


def render_page_2(summary: dict[str, Any]) -> Path:
    bg = Image.open(REG_DIR / "bg_page_1.png").convert("RGBA")

    # Scatter: Security & Support Bundle
    bundles = summary["segment_breakdowns"]["by_security_support_bundle"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor="white")
    xs = [b["total_mrr_usd"] / 1000.0 for b in bundles]
    ys = [b["churn_rate_pct"] for b in bundles]
    sz = [b["customers"] * 0.28 for b in bundles]
    cs = [RISK_RED if b["security_support_bundle"] == "Neither" else (EMERALD if b["security_support_bundle"] == "Both" else BLUE) for b in bundles]
    ax.scatter(xs, ys, s=sz, c=cs, alpha=0.82, edgecolors="white", linewidth=1.5)
    offsets = {
        "Security Only": (-8, -16),
        "Support Only": (10, 10),
        "No Internet": (18, 8),
        "Both": (0, 10),
        "Neither": (0, 10),
    }
    for b, xv, yv in zip(bundles, xs, ys):
        lbl = b["security_support_bundle"]
        ax.annotate(lbl, (xv, yv), xytext=offsets.get(lbl, (0, 8)), textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold", color=SLATE_DARK)
    ax.set_xlabel("Total MRR ($K)", fontsize=8.8)
    ax.set_ylabel("Logo Churn %", fontsize=8.8)
    ax.set_ylim(0, 62)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_title("Security & Support Bundle: Total MRR vs Churn Rate", loc="left", fontsize=10, fontweight="bold", color=FOREST, pad=8)
    fig.tight_layout()
    _paste_chart(bg, fig, 224, 102, 488, 276)

    # Donut: Churned MRR by Internet Service
    inet = summary["segment_breakdowns"]["by_internet_service"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor="white")
    vals = [r["churned_mrr_usd"] for r in inet]
    lbls = [f"{r['internet_service']}\n({r['share_of_churned_mrr_pct']:.1f}%)" for r in inet]
    ax.pie(vals, labels=lbls, colors=[RISK_RED, BLUE, "#94A3B8"], startangle=140, wedgeprops={"width": 0.42, "edgecolor": "white"}, textprops={"fontsize": 8.6, "weight": "bold"})
    ax.set_title("Churned MRR ($) Share by Internet Service", loc="left", fontsize=10, fontweight="bold", color=FOREST, pad=8)
    fig.tight_layout()
    _paste_chart(bg, fig, 752, 102, 488, 276)

    # Bottom Matrix: Tenure Cohort Scorecard
    cohorts = summary["segment_breakdowns"]["by_tenure_cohort"]
    headers = ["Tenure Cohort", "Customers", "Logo Churn %", "Retention %", "Churned MRR ($)", "Churned ARR ($)"]
    rows = [
        [c["tenure_cohort"], f"{c['customers']:,}", f"{c['churn_rate_pct']:.2f}%", f"{c['retention_rate_pct']:.2f}%", f"${c['churned_mrr_usd']:,.2f}", f"${c['churned_arr_usd']:,.2f}"]
        for c in cohorts
    ]
    _draw_table(bg, 224, 414, 1016, 278, "Tenure Cohort Retention & Revenue-at-Risk Scorecard", headers, rows)

    out = IMAGES_DIR / "dashboard_page2_cohort.png"
    bg.convert("RGB").save(out, quality=95)
    return out


def render_page_3(summary: dict[str, Any], df: pd.DataFrame) -> Path:
    bg = Image.open(REG_DIR / "bg_page_2.png").convert("RGBA")

    # Top-left Bar: Actionable At-Risk ARR by Contract Type
    by_con = df.groupby("contract_type")["actionable_at_risk_arr"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor="white")
    y_c = np.arange(len(by_con))
    vals_k = by_con.values / 1000.0
    cols = [RISK_RED if idx == len(vals_k) - 1 else "#94A3B8" for idx in range(len(vals_k))]
    ax.barh(y_c, vals_k, color=cols, height=0.52)
    ax.set_yticks(y_c)
    ax.set_yticklabels(by_con.index, fontsize=9)
    ax.set_xlim(0, max(vals_k) * 1.25)
    ax.set_xlabel("Actionable Active ARR ($K)", fontsize=8.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for idx, v in enumerate(vals_k):
        ax.text(v + 12, idx, f"${v:,.1f}K", va="center", fontsize=8.8, fontweight="bold", color=cols[idx], parse_math=False)
    ax.set_title("Actionable At-Risk ARR ($) by Contract Type", loc="left", fontsize=10, fontweight="bold", color=FOREST, pad=8)
    fig.tight_layout()
    _paste_chart(bg, fig, 224, 102, 488, 276)

    # Top-right Donut: Portfolio Share by Intervention Tier
    t_counts = df["intervention_tier"].value_counts()
    order = ["Tier 1: High Risk (Call)", "Tier 2: Elevated (Email)", "Tier 3: Low Risk (Monitor)"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor="white")
    vals = [int(t_counts.get(k, 0)) for k in order]
    lbls = [f"{k.split(':')[0]}\n({v:,})" for k, v in zip(order, vals)]
    ax.pie(vals, labels=lbls, colors=[RISK_RED, AMBER, EMERALD], startangle=130, wedgeprops={"width": 0.42, "edgecolor": "white"}, textprops={"fontsize": 8.6, "weight": "bold"})
    ax.set_title("Customer Portfolio Share by Intervention Tier", loc="left", fontsize=10, fontweight="bold", color=FOREST, pad=8)
    fig.tight_layout()
    _paste_chart(bg, fig, 752, 102, 488, 276)

    # Bottom-left Combo: Charge Tier
    tiers = summary["segment_breakdowns"]["by_monthly_charge_tier"]
    fig, ax1 = plt.subplots(figsize=(5.5, 3.2), facecolor="white")
    x = np.arange(len(tiers))
    lbls = [t["monthly_charge_tier"].replace(" (", "\n(") for t in tiers]
    mrr_k = [t["churned_mrr_usd"] / 1000.0 for t in tiers]
    mrr_r = [t["mrr_churn_rate_pct"] for t in tiers]
    ax1.bar(x, mrr_k, width=0.52, color=TEAL, alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.2, parse_math=False)
    ax1.set_ylabel("Churned MRR ($K)", fontsize=8.6, color=FOREST)
    ax1.spines["top"].set_visible(False)
    ax2 = ax1.twinx()
    ax2.plot(x, mrr_r, color=RISK_RED, marker="o", linewidth=2.2)
    ax2.set_ylabel("MRR Churn %", fontsize=8.6, color=RISK_RED)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.spines["top"].set_visible(False)
    ax1.set_title("Churned MRR & Rate by Charge Tier", loc="left", fontsize=10, fontweight="bold", color=FOREST, pad=8)
    fig.tight_layout()
    _paste_chart(bg, fig, 224, 414, 488, 278)

    # Bottom-right Matrix: 2-Tier Intervention Exposure
    roi = summary["predictive_metrics"]["two_tier_policy_and_net_roi"]
    t_rows = []
    for tb in roi["tier_breakdown"]:
        t_rows.append([
            tb["tier"].split(" (")[0],
            f"{tb['active_customers']:,}",
            f"${tb['gross_arr_usd']/1000:.1f}K",
            f"{tb['avg_calibrated_prob_pct']:.1f}%",
        ])
    act = roi["actionable_cohort_summary"]
    t_rows.append(["Tier 3: Monitor", f"{act['low_risk_active_customers']:,}", "$2,882.0K", f"{act['low_risk_avg_prob_pct']:.1f}%"])
    _draw_table(bg, 752, 414, 488, 278, "Active 2-Tier Exposure & Calibrated Risk", ["Tier", "Active", "Gross ARR", "Avg Risk"], t_rows)

    out = IMAGES_DIR / "dashboard_page3_ml_risk.png"
    bg.convert("RGB").save(out, quality=95)
    return out


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    df = pd.read_csv(BI_READY_CSV)
    created = [
        str(render_page_1(summary).relative_to(ROOT_DIR)).replace("\\", "/"),
        str(render_page_2(summary).relative_to(ROOT_DIR)).replace("\\", "/"),
        str(render_page_3(summary, df).relative_to(ROOT_DIR)).replace("\\", "/"),
    ]
    print(json.dumps({"dashboard_previews_created": created}, indent=2))


if __name__ == "__main__":
    main()
