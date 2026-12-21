"""
Generate a Formatted Multi-Tab Executive Excel Workbook with Live Formulas.

Output:
  - analysis/telco_churn_executive_workbook.xlsx
Tabs:
  1. Executive_Summary  (live SUM / COUNTIF / SUMIF / division formulas pointing to Scored_Data)
  2. Cohort_&_Segments  (live COUNTIFS / SUMIFS breakdown across Tenure Cohorts & Contract Types)
  3. ML_Calibration_ROI (calibrated model comparison, Brier/ECE, and Net ROI sensitivity table)
  4. Scored_Data        (clean 7,043-row table enriched with calibrated ML probabilities & 2-tier policy)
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
            max_len = max(max_len, 14 if val.startswith("=") else len(val))
        ws.column_dimensions[col_letter].width = max(min_w, min(max_w, max_len + 4))


def build_workbook() -> Path:
    df = pd.read_csv(BI_READY_CSV)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    last_row = len(df) + 1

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
        "calibrated_churn_prob",
        "intervention_tier",
        "actionable_at_risk_mrr",
        "actionable_at_risk_arr",
    ]
    sub_df = df[export_cols].copy()
    col_letter = {c: get_column_letter(i + 1) for i, c in enumerate(export_cols)}

    wb = openpyxl.Workbook()

    # 1. Executive Summary Tab
    ws_exec = wb.active
    ws_exec.title = "Executive_Summary"
    ws_exec["A1"] = "Telco Customer Churn, Cohort Retention & Revenue-at-Risk — Executive Scorecard"
    ws_exec["A1"].font = TITLE_FONT
    ws_exec["A2"] = "All KPIs below are computed dynamically via live Excel formulas referencing Scored_Data."
    ws_exec["A2"].font = Font(name="Calibri", size=10, italic=True, color="475569")

    for idx, h in enumerate(["Metric", "Live Formula Value", "Business Interpretation"], 1):
        ws_exec.cell(row=4, column=idx, value=h)
    _style_header(ws_exec, 4, 3)

    c_id = col_letter["customer_id"]
    c_ch = col_letter["churn_flag"]
    c_mrr = col_letter["monthly_charges"]
    c_arr = col_letter["annual_revenue_run_rate"]
    c_mrr_l = col_letter["mrr_lost"]
    c_arr_l = col_letter["arr_lost"]
    c_act_mrr = col_letter["actionable_at_risk_mrr"]
    c_act_arr = col_letter["actionable_at_risk_arr"]
    c_tier = col_letter["intervention_tier"]

    kpi_rows = [
        ("Total Customers", f"=COUNTA(Scored_Data!{c_id}2:{c_id}{last_row})", "#,##0", "Total active + churned accounts in snapshot"),
        ("Churned Customers", f"=SUM(Scored_Data!{c_ch}2:{c_ch}{last_row})", "#,##0", "Customers lost in snapshot"),
        ("Retained Customers", "=B5-B6", "#,##0", "Currently active subscriber base"),
        ("Logo Churn Rate (%)", "=B6/B5", "0.00%", "Unweighted customer attrition rate"),
        ("Total Portfolio MRR ($)", f"=SUM(Scored_Data!{c_mrr}2:{c_mrr}{last_row})", "$#,##0.00", "Total monthly recurring revenue"),
        ("Churned MRR ($)", f"=SUM(Scored_Data!{c_mrr_l}2:{c_mrr_l}{last_row})", "$#,##0.00", "Monthly revenue lost to churn"),
        ("MRR Churn Rate (%)", "=B10/B9", "0.00%", "Revenue churn exceeds logo churn by +3.96 pp"),
        ("Total Portfolio ARR ($)", f"=SUM(Scored_Data!{c_arr}2:{c_arr}{last_row})", "$#,##0.00", "Annualized run-rate (MRR x 12)"),
        ("Churned ARR ($)", f"=SUM(Scored_Data!{c_arr_l}2:{c_arr_l}{last_row})", "$#,##0.00", "Annualized revenue leakage"),
        ("Active Tier 1 High-Risk Customers (Call)", f'=COUNTIFS(Scored_Data!{c_ch}2:{c_ch}{last_row},0,Scored_Data!{c_tier}2:{c_tier}{last_row},"Tier 1: High Risk (Call)")', "#,##0", "Retained accounts with calibrated prob >= 0.50"),
        ("Active Tier 2 Elevated Customers (Email)", f'=COUNTIFS(Scored_Data!{c_ch}2:{c_ch}{last_row},0,Scored_Data!{c_tier}2:{c_tier}{last_row},"Tier 2: Elevated (Email)")', "#,##0", "Retained accounts with prob 0.3397 to 0.4999"),
        ("Total Actionable At-Risk MRR ($)", f"=SUM(Scored_Data!{c_act_mrr}2:{c_act_mrr}{last_row})", "$#,##0.00", "Combined Tier 1 + Tier 2 active MRR"),
        ("Total Actionable At-Risk ARR ($)", f"=SUM(Scored_Data!{c_act_arr}2:{c_act_arr}{last_row})", "$#,##0.00", "Combined Tier 1 + Tier 2 active ARR"),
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

    # 2. Cohort & Segments Tab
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

    for idx, coh in enumerate(["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"]):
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

    ws_seg.cell(row=10, column=1, value="Total").font = BOLD_FONT
    for c_idx, formula, fmt in [
        (2, "=SUM(B5:B9)", "#,##0"),
        (3, "=SUM(C5:C9)", "#,##0"),
        (4, "=C10/B10", "0.00%"),
        (5, "=1-D10", "0.00%"),
        (6, "=SUM(F5:F9)", "$#,##0.00"),
        (7, "=SUM(G5:G9)", "$#,##0.00"),
        (8, "=G10/F10", "0.00%"),
        (9, "=SUM(I5:I9)", "$#,##0.00"),
    ]:
        cell = ws_seg.cell(row=10, column=c_idx, value=formula)
        cell.number_format = fmt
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

    # 3. ML Calibration & Net ROI Tab
    ws_ml = wb.create_sheet("ML_Calibration_ROI")
    ws_ml["A1"] = "Calibrated Churn Models (PR-Curve Tuning + Brier/ECE) & Net ROI Sensitivity"
    ws_ml["A1"].font = TITLE_FONT

    ml_hdrs = [
        "Model", "PR-AUC", "ROC-AUC", "Brier Score", "Calibration ECE",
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
            (m["brier_score"], "0.0000"),
            (m["calibration_ece"], "0.0000"),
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

    ws_ml["A10"] = "Net ROI Sensitivity Table (Subtracting Outreach + TP Save Offer + 30% FP Offer Leakage)"
    ws_ml["A10"].font = SECTION_FONT
    roi_hdrs = [
        "Save Rate", "Tier 1 Net ARR ($)", "Tier 2 Net ARR ($)",
        "Combined Gross Saved ($)", "Total Campaign Cost ($)", "FP Leakage Cost ($)",
        "Combined Net ARR ($)", "Combined Net ROI (%)"
    ]
    for i, h in enumerate(roi_hdrs, 1):
        ws_ml.cell(row=12, column=i, value=h)
    _style_header(ws_ml, 12, len(roi_hdrs))

    for idx, sc in enumerate(summary["predictive_metrics"]["two_tier_policy_and_net_roi"]["net_roi_sensitivity_table"]):
        r = 13 + idx
        ws_ml.cell(row=r, column=1, value=sc["save_rate_pct"] / 100.0).number_format = "0%"
        ws_ml.cell(row=r, column=2, value=sc["tier1_net_arr_usd"]).number_format = "$#,##0.00"
        ws_ml.cell(row=r, column=3, value=sc["tier2_net_arr_usd"]).number_format = "$#,##0.00"
        ws_ml.cell(row=r, column=4, value=sc["combined_gross_saved_arr_usd"]).number_format = "$#,##0.00"
        ws_ml.cell(row=r, column=5, value=sc["combined_total_cost_usd"]).number_format = "$#,##0.00"
        ws_ml.cell(row=r, column=6, value=sc["combined_fp_leakage_cost_usd"]).number_format = "$#,##0.00"
        ws_ml.cell(row=r, column=7, value=f"=D{r}-E{r}").number_format = "$#,##0.00"
        ws_ml.cell(row=r, column=8, value=f"=G{r}/E{r}").number_format = "0.0%"
        for c in range(1, 9):
            ws_ml.cell(row=r, column=c).border = THIN_BORDER
            if sc["save_rate_pct"] == 20:
                ws_ml.cell(row=r, column=c).fill = SUBHDR_FILL
                ws_ml.cell(row=r, column=c).font = BOLD_FONT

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
