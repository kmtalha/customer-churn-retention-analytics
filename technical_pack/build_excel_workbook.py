"""
Generate a Formatted Multi-Tab Executive Excel Workbook with Live Formulas.

Output:
  - analysis/telco_churn_executive_workbook.xlsx
Tabs:
  1. Executive_Summary  (live SUM / COUNTIF / SUMIF / division formulas pointing to Scored_Data)
  2. Cohort_&_Segments  (live COUNTIFS / SUMIFS breakdown across Tenure Cohorts & Contract Types)
  3. ML_Model_&_ROI     (model comparison, PR-curve threshold lift, and live ROI scenario formulas)
  4. Scored_Data        (clean 7,043-row table enriched with ML risk probabilities & tiers)
"""
from __future__ import annotations

import json
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT_DIR = Path(__file__).resolve().parent.parent
BI_READY_CSV = ROOT_DIR / "analysis" / "telco_churn_bi_ready.csv"
SUMMARY_JSON = ROOT_DIR / "analysis" / "state" / "03_eda_summary.json"
OUT_XLSX = ROOT_DIR / "analysis" / "telco_churn_executive_workbook.xlsx"

FOREST_FILL = PatternFill("solid", fgColor="064E3B")
SUBHDR_FILL = PatternFill("solid", fgColor="ECFDF5")
ZEBRA_FILL = PatternFill("solid", fgColor="F8FAFC")
RISK_FILL = PatternFill("solid", fgColor="FFF1F2")
WHITE_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=15, bold=True, color="064E3B")
SECTION_FONT = Font(name="Calibri", size=12, bold=True, color="064E3B")
BOLD_FONT = Font(name="Calibri", size=10.5, bold=True, color="0F172A")
BODY_FONT = Font(name="Calibri", size=10.5, color="1E293B")
THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def _style_header(ws: openpyxl.worksheet.worksheet.Worksheet, row: int, max_col: int) -> None:
    for col in range(1, max_col + 1):
        cell = ws.cell(row=row, column=col)
        cell.fill = FOREST_FILL
        cell.font = WHITE_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws.row_dimensions[row].height = 24


def _autofit(ws: openpyxl.worksheet.worksheet.Worksheet, min_w: int = 12, max_w: int = 38) -> None:
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col[:200]:
            val = "" if cell.value is None else str(cell.value)
            if val.startswith("="):
                max_len = max(max_len, 14)
            else:
                max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = max(min_w, min(max_w, max_len + 4))


def build_workbook() -> Path:
    df = pd.read_csv(BI_READY_CSV)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    n_rows = len(df)
    last_row = n_rows + 1

    # Select clean business columns for Scored_Data tab
    export_cols = [
        "customer_id",
        "contract_type",
        "internet_service",
        "payment_method",
        "tenure_cohort",
        "tenure_months",
        "security_support_bundle",
        "monthly_charge_tier",
        "monthly_charges",
        "annual_revenue_run_rate",
        "churn_flag",
        "churn_status",
        "mrr_lost",
        "arr_lost",
        "predicted_churn_prob",
        "risk_tier",
        "active_at_risk_mrr",
        "active_at_risk_arr",
    ]
    sub_df = df[export_cols].copy()

    # Map column letters in Scored_Data
    col_letter = {c: get_column_letter(i + 1) for i, c in enumerate(export_cols)}

    wb = openpyxl.Workbook()

    # 1. Executive Summary Tab
    ws_exec = wb.active
    ws_exec.title = "Executive_Summary"
    ws_exec.views.sheetView[0].showGridLines = True

    ws_exec["A1"] = "Telco Customer Churn, Cohort Retention & Revenue-at-Risk — Executive Scorecard"
    ws_exec["A1"].font = TITLE_FONT
    ws_exec["A2"] = "All KPIs below are computed dynamically via live Excel formulas referencing the Scored_Data tab."
    ws_exec["A2"].font = Font(name="Calibri", size=10, italic=True, color="475569")

    headers = ["Metric", "Live Formula Value", "Business Interpretation"]
    for idx, h in enumerate(headers, 1):
        ws_exec.cell(row=4, column=idx, value=h)
    _style_header(ws_exec, 4, 3)

    c_id = col_letter["customer_id"]
    c_ch = col_letter["churn_flag"]
    c_mrr = col_letter["monthly_charges"]
    c_arr = col_letter["annual_revenue_run_rate"]
    c_mrr_l = col_letter["mrr_lost"]
    c_arr_l = col_letter["arr_lost"]
    c_hr_mrr = col_letter["active_at_risk_mrr"]
    c_hr_arr = col_letter["active_at_risk_arr"]
    c_tier = col_letter["risk_tier"]

    kpi_rows = [
        ("Total Customers", f"=COUNTA(Scored_Data!{c_id}2:{c_id}{last_row})", "#,##0", "Total active + churned accounts in snapshot"),
        ("Churned Customers", f"=SUM(Scored_Data!{c_ch}2:{c_ch}{last_row})", "#,##0", "Customers lost in current billing snapshot"),
        ("Retained Customers", "=B5-B6", "#,##0", "Currently active subscriber base"),
        ("Logo Churn Rate (%)", "=B6/B5", "0.00%", "Unweighted customer attrition rate"),
        ("Total Portfolio MRR ($)", f"=SUM(Scored_Data!{c_mrr}2:{c_mrr}{last_row})", "$#,##0.00", "Total monthly recurring revenue"),
        ("Churned MRR ($)", f"=SUM(Scored_Data!{c_mrr_l}2:{c_mrr_l}{last_row})", "$#,##0.00", "Monthly revenue lost to churn"),
        ("MRR Churn Rate (%)", "=B10/B9", "0.00%", "Revenue churn exceeds logo churn by +3.96 pp"),
        ("Total Portfolio ARR ($)", f"=SUM(Scored_Data!{c_arr}2:{c_arr}{last_row})", "$#,##0.00", "Annualized run-rate (MRR x 12)"),
        ("Churned ARR ($)", f"=SUM(Scored_Data!{c_arr_l}2:{c_arr_l}{last_row})", "$#,##0.00", "Annualized revenue leakage"),
        ("Avg Monthly Charge — Churned ($)", f"=AVERAGEIF(Scored_Data!{c_ch}2:{c_ch}{last_row},1,Scored_Data!{c_mrr}2:{c_mrr}{last_row})", "$#,##0.00", "Higher ARPU accounts leave at higher rates"),
        ("Avg Monthly Charge — Retained ($)", f"=AVERAGEIF(Scored_Data!{c_ch}2:{c_ch}{last_row},0,Scored_Data!{c_mrr}2:{c_mrr}{last_row})", "$#,##0.00", "Baseline retained subscriber ARPU"),
        ("Active High-Risk Customers (ML)", f'=COUNTIFS(Scored_Data!{c_ch}2:{c_ch}{last_row},0,Scored_Data!{c_tier}2:{c_tier}{last_row},"High Risk")', "#,##0", "Retained accounts with churn prob >= 50%"),
        ("Active High-Risk Gross MRR ($)", f"=SUM(Scored_Data!{c_hr_mrr}2:{c_hr_mrr}{last_row})", "$#,##0.00", "Immediate monthly exposure in active base"),
        ("Active High-Risk Gross ARR ($)", f"=SUM(Scored_Data!{c_hr_arr}2:{c_hr_arr}{last_row})", "$#,##0.00", "Immediate annualized exposure in active base"),
    ]

    for offset, (label, formula, fmt, note) in enumerate(kpi_rows):
        r = 5 + offset
        ws_exec.cell(row=r, column=1, value=label).font = BOLD_FONT
        val_cell = ws_exec.cell(row=r, column=2, value=formula)
        val_cell.number_format = fmt
        val_cell.font = BOLD_FONT
        val_cell.alignment = Alignment(horizontal="right")
        ws_exec.cell(row=r, column=3, value=note).font = BODY_FONT
        for c in range(1, 4):
            ws_exec.cell(row=r, column=c).border = THIN_BORDER
            if offset % 2 == 1:
                ws_exec.cell(row=r, column=c).fill = ZEBRA_FILL

    # 2. Cohort & Segments Tab (Live COUNTIF / SUMIF formulas)
    ws_seg = wb.create_sheet("Cohort_&_Segments")
    ws_seg["A1"] = "Tenure Cohort Retention & Contract Type Breakdown (Live Excel Formulas)"
    ws_seg["A1"].font = TITLE_FONT

    c_coh = col_letter["tenure_cohort"]
    c_con = col_letter["contract_type"]

    ws_seg["A3"] = "1. Tenure Cohort Retention Table"
    ws_seg["A3"].font = SECTION_FONT
    seg_hdrs = ["Tenure Cohort", "Customers", "Churned", "Logo Churn %", "Retention %", "Total MRR ($)", "Churned MRR ($)", "MRR Churn %", "Churned ARR ($)"]
    for i, h in enumerate(seg_hdrs, 1):
        ws_seg.cell(row=4, column=i, value=h)
    _style_header(ws_seg, 4, len(seg_hdrs))

    cohorts = ["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"]
    for idx, coh in enumerate(cohorts):
        r = 5 + idx
        ws_seg.cell(row=r, column=1, value=coh).font = BOLD_FONT
        ws_seg.cell(row=r, column=2, value=f'=COUNTIF(Scored_Data!{c_coh}$2:{c_coh}${last_row},A{r})').number_format = "#,##0"
        ws_seg.cell(row=r, column=3, value=f'=COUNTIFS(Scored_Data!{c_coh}$2:{c_coh}${last_row},A{r},Scored_Data!{c_ch}$2:{c_ch}${last_row},1)').number_format = "#,##0"
        ws_seg.cell(row=r, column=4, value=f"=IF(B{r}=0,0,C{r}/B{r})").number_format = "0.00%"
        ws_seg.cell(row=r, column=5, value=f"=1-D{r}").number_format = "0.00%"
        ws_seg.cell(row=r, column=6, value=f'=SUMIF(Scored_Data!{c_coh}$2:{c_coh}${last_row},A{r},Scored_Data!{c_mrr}$2:{c_mrr}${last_row})').number_format = "$#,##0.00"
        ws_seg.cell(row=r, column=7, value=f'=SUMIF(Scored_Data!{c_coh}$2:{c_coh}${last_row},A{r},Scored_Data!{c_mrr_l}$2:{c_mrr_l}${last_row})').number_format = "$#,##0.00"
        ws_seg.cell(row=r, column=8, value=f"=IF(F{r}=0,0,G{r}/F{r})").number_format = "0.00%"
        ws_seg.cell(row=r, column=9, value=f"=G{r}*12").number_format = "$#,##0.00"
        for c in range(1, 10):
            ws_seg.cell(row=r, column=c).border = THIN_BORDER
            if idx == 0:
                ws_seg.cell(row=r, column=c).fill = RISK_FILL

    # Totals row for cohorts
    ws_seg.cell(row=10, column=1, value="Total").font = BOLD_FONT
    ws_seg.cell(row=10, column=2, value="=SUM(B5:B9)").number_format = "#,##0"
    ws_seg.cell(row=10, column=3, value="=SUM(C5:C9)").number_format = "#,##0"
    ws_seg.cell(row=10, column=4, value="=C10/B10").number_format = "0.00%"
    ws_seg.cell(row=10, column=5, value="=1-D10").number_format = "0.00%"
    ws_seg.cell(row=10, column=6, value="=SUM(F5:F9)").number_format = "$#,##0.00"
    ws_seg.cell(row=10, column=7, value="=SUM(G5:G9)").number_format = "$#,##0.00"
    ws_seg.cell(row=10, column=8, value="=G10/F10").number_format = "0.00%"
    ws_seg.cell(row=10, column=9, value="=SUM(I5:I9)").number_format = "$#,##0.00"
    for c in range(1, 10):
        ws_seg.cell(row=10, column=c).font = BOLD_FONT
        ws_seg.cell(row=10, column=c).fill = SUBHDR_FILL
        ws_seg.cell(row=10, column=c).border = THIN_BORDER

    ws_seg["A13"] = "2. Contract Type Breakdown"
    ws_seg["A13"].font = SECTION_FONT
    for i, h in enumerate(["Contract Type"] + seg_hdrs[1:], 1):
        ws_seg.cell(row=14, column=i, value=h)
    _style_header(ws_seg, 14, len(seg_hdrs))

    for idx, ctype in enumerate(["Month-to-month", "One year", "Two year"]):
        r = 15 + idx
        ws_seg.cell(row=r, column=1, value=ctype).font = BOLD_FONT
        ws_seg.cell(row=r, column=2, value=f'=COUNTIF(Scored_Data!{c_con}$2:{c_con}${last_row},A{r})').number_format = "#,##0"
        ws_seg.cell(row=r, column=3, value=f'=COUNTIFS(Scored_Data!{c_con}$2:{c_con}${last_row},A{r},Scored_Data!{c_ch}$2:{c_ch}${last_row},1)').number_format = "#,##0"
        ws_seg.cell(row=r, column=4, value=f"=IF(B{r}=0,0,C{r}/B{r})").number_format = "0.00%"
        ws_seg.cell(row=r, column=5, value=f"=1-D{r}").number_format = "0.00%"
        ws_seg.cell(row=r, column=6, value=f'=SUMIF(Scored_Data!{c_con}$2:{c_con}${last_row},A{r},Scored_Data!{c_mrr}$2:{c_mrr}${last_row})').number_format = "$#,##0.00"
        ws_seg.cell(row=r, column=7, value=f'=SUMIF(Scored_Data!{c_con}$2:{c_con}${last_row},A{r},Scored_Data!{c_mrr_l}$2:{c_mrr_l}${last_row})').number_format = "$#,##0.00"
        ws_seg.cell(row=r, column=8, value=f"=IF(F{r}=0,0,G{r}/F{r})").number_format = "0.00%"
        ws_seg.cell(row=r, column=9, value=f"=G{r}*12").number_format = "$#,##0.00"
        for c in range(1, 10):
            ws_seg.cell(row=r, column=c).border = THIN_BORDER
            if idx == 0:
                ws_seg.cell(row=r, column=c).fill = RISK_FILL

    # 3. ML Model & ROI Tab
    ws_ml = wb.create_sheet("ML_Model_&_ROI")
    ws_ml["A1"] = "Predictive Churn Models (PR-Curve Threshold Tuning) & Retention ROI Simulation"
    ws_ml["A1"].font = TITLE_FONT

    ml_hdrs = [
        "Model", "PR-AUC", "ROC-AUC", "Default Recall (0.50)", "Default F1 (0.50)",
        "PR-Tuned Threshold", "Tuned Precision", "Tuned Recall", "Tuned F1", "Top-Decile Lift"
    ]
    for i, h in enumerate(ml_hdrs, 1):
        ws_ml.cell(row=3, column=i, value=h)
    _style_header(ws_ml, 3, len(ml_hdrs))

    for idx, m in enumerate(summary["predictive_metrics"]["model_comparison"]):
        r = 4 + idx
        vals = [
            (m["model"], "@"),
            (m["pr_auc"], "0.0000"),
            (m["roc_auc"], "0.0000"),
            (m["default_recall"], "0.00%"),
            (m["default_f1"], "0.00%"),
            (m["pr_tuned_threshold"], "0.0000"),
            (m["tuned_precision"], "0.00%"),
            (m["tuned_recall"], "0.00%"),
            (m["tuned_f1"], "0.00%"),
            (m["top_decile_lift"], '0.00"x"'),
        ]
        for c, (v, fmt) in enumerate(vals, 1):
            cell = ws_ml.cell(row=r, column=c, value=v)
            cell.number_format = fmt
            cell.border = THIN_BORDER
            if m["model"] == summary["predictive_metrics"]["champion_model"]:
                cell.fill = SUBHDR_FILL
                cell.font = BOLD_FONT

    ws_ml["A9"] = "Retention Campaign ROI Scenarios (Applied to Probability-Weighted Expected ARR Loss)"
    ws_ml["A9"].font = SECTION_FONT
    ws_ml["A10"] = "Expected Annual Loss (Active High-Risk Cohort)"
    ws_ml["B10"] = summary["predictive_metrics"]["active_high_risk_exposure"]["probability_weighted_arr_at_risk_usd"]
    ws_ml["B10"].number_format = "$#,##0.00"
    ws_ml["B10"].font = BOLD_FONT

    roi_hdrs = ["Scenario", "Target Save Rate", "MRR Saved ($/mo)", "ARR Saved ($/yr)"]
    for i, h in enumerate(roi_hdrs, 1):
        ws_ml.cell(row=12, column=i, value=h)
    _style_header(ws_ml, 12, 4)

    for idx, sc in enumerate(summary["predictive_metrics"]["retention_roi_scenarios"]):
        r = 13 + idx
        ws_ml.cell(row=r, column=1, value=sc["scenario"]).font = BOLD_FONT
        ws_ml.cell(row=r, column=2, value=sc["save_rate_pct"] / 100.0).number_format = "0.0%"
        ws_ml.cell(row=r, column=3, value=f"=D{r}/12").number_format = "$#,##0.00"
        ws_ml.cell(row=r, column=4, value=f"=$B$10*B{r}").number_format = "$#,##0.00"
        for c in range(1, 5):
            ws_ml.cell(row=r, column=c).border = THIN_BORDER

    # 4. Scored_Data Tab
    ws_data = wb.create_sheet("Scored_Data")
    for c_idx, col_name in enumerate(export_cols, 1):
        ws_data.cell(row=1, column=c_idx, value=col_name)
    _style_header(ws_data, 1, len(export_cols))

    for r_idx, row_vals in enumerate(sub_df.itertuples(index=False, name=None), 2):
        for c_idx, val in enumerate(row_vals, 1):
            ws_data.cell(row=r_idx, column=c_idx, value=val)
    ws_data.freeze_panes = "A2"

    for ws in (ws_exec, ws_seg, ws_ml):
        _autofit(ws)
    _autofit(ws_data, min_w=12, max_w=26)

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)
    return OUT_XLSX


if __name__ == "__main__":
    p = build_workbook()
    print(json.dumps({"workbook_created": str(p.relative_to(ROOT_DIR)).replace("\\", "/")}, indent=2))
