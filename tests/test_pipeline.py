"""
Automated Data Quality, Reconciliation, SQL, ML, BI & Reproducibility Test Suite.
Run via: pytest -v
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEANED_CSV = ROOT / "analysis" / "cleaned_data.csv"
BI_READY_CSV = ROOT / "analysis" / "telco_churn_bi_ready.csv"
CLEAN_LOG_JSON = ROOT / "analysis" / "state" / "02_clean_log.json"
EDA_SUMMARY_JSON = ROOT / "analysis" / "state" / "03_eda_summary.json"
CHARTS_DIR = ROOT / "analysis" / "charts"
POWERBI_DIR = ROOT / "analysis" / "powerbi"
EXCEL_FILE = ROOT / "analysis" / "telco_churn_executive_workbook.xlsx"
NOTEBOOK_FILE = ROOT / "notebooks" / "01_telco_churn_cohort_revenue_at_risk.ipynb"
QUERIES_DIR = ROOT / "queries"

EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s\-]?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,5}|01[3-9]\d{8}|\(\d{3}\)\s?\d{3}-\d{4})(?!\w)"
)
FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|TRUNCATE|ALTER|GRANT|CREATE|REPLACE|COPY|ATTACH|PRAGMA)\b",
    re.IGNORECASE,
)
HARDCODED_PATH_RE = re.compile(r'File\.Contents\(\s*"(?:[A-Za-z]:\\|/(?:Users|home)/)[^"]+"\s*\)', re.IGNORECASE)


def test_cleaned_row_counts_and_imputation() -> None:
    df = pd.read_csv(CLEANED_CSV)
    log = json.loads(CLEAN_LOG_JSON.read_text(encoding="utf-8"))

    assert len(df) == 7043
    assert log["rows_before"] == 7043
    assert log["rows_after"] == 7043
    assert log["rows_dropped"] == 0
    assert df["customer_id"].nunique() == 7043
    assert df["total_charges"].isna().sum() == 0
    assert int(df["total_charges_imputed"].sum()) == 11
    assert (df.loc[df["total_charges_imputed"] == 1, "tenure_months"] == 0).all()
    assert set(df["phone_service"].unique()) == {"Yes", "No"}


def test_zero_raw_pii_in_processed_data() -> None:
    for path in (CLEANED_CSV, BI_READY_CSV):
        raw_text = path.read_text(encoding="utf-8")
        assert EMAIL_RE.search(raw_text) is None, f"Email PII leak in {path.name}"
        assert SSN_RE.search(raw_text) is None, f"SSN PII leak in {path.name}"
        assert PHONE_RE.search(raw_text) is None, f"Phone PII leak in {path.name}"


def test_zero_delta_accounting_reconciliation() -> None:
    df = pd.read_csv(CLEANED_CSV)
    summary = json.loads(EDA_SUMMARY_JSON.read_text(encoding="utf-8"))
    rec = summary["accounting_reconciliation"]

    assert rec["contract_grain_mrr_delta"] == 0.0
    assert rec["cohort_grain_mrr_delta"] == 0.0
    assert rec["mrr_lost_reconciliation_delta"] == 0.0
    assert rec["arr_to_mrr_12x_delta"] == 0.0
    assert abs(df["monthly_charges"].sum() - summary["headline_kpis"]["total_mrr_usd"]) < 0.01
    assert abs(df["mrr_lost"].sum() - summary["headline_kpis"]["churned_mrr_usd"]) < 0.01


def test_readonly_sql_queries_execute_and_reconcile() -> None:
    sql_files = sorted(QUERIES_DIR.glob("*.sql"))
    assert len(sql_files) == 4

    con = duckdb.connect(":memory:")
    summary = json.loads(EDA_SUMMARY_JSON.read_text(encoding="utf-8"))

    for sf in sql_files:
        text = sf.read_text(encoding="utf-8")
        no_comments = re.sub(r"--[^\n]*", " ", text)
        assert FORBIDDEN_SQL_RE.search(no_comments) is None, f"Mutating SQL detected in {sf.name}"

        local_sql = text.replace("analysis/cleaned_data.csv", CLEANED_CSV.as_posix()).replace(
            "analysis/telco_churn_bi_ready.csv", BI_READY_CSV.as_posix()
        )
        res = con.sql(local_sql).df()
        assert len(res) >= 1, f"{sf.name} returned 0 rows"

        if sf.name.startswith("01_"):
            assert int(res.loc[0, "total_customers"]) == summary["headline_kpis"]["total_customers"]
            assert abs(float(res.loc[0, "total_mrr_usd"]) - summary["headline_kpis"]["total_mrr_usd"]) < 0.01
            assert abs(float(res.loc[0, "churned_mrr_usd"]) - summary["headline_kpis"]["churned_mrr_usd"]) < 0.01


def test_pr_curve_threshold_tuning_improves_recall_and_f1() -> None:
    summary = json.loads(EDA_SUMMARY_JSON.read_text(encoding="utf-8"))
    pred = summary["predictive_metrics"]
    champ = next(m for m in pred["model_comparison"] if m["model"] == pred["champion_model"])

    assert champ["pr_tuned_threshold"] < 0.5
    assert champ["tuned_recall"] > champ["default_recall"] + 0.10
    assert champ["tuned_f1"] > champ["default_f1"]
    assert champ["pr_auc"] > 0.60
    assert champ["roc_auc"] > 0.80


def test_deliverables_charts_excel_powerbi_notebook() -> None:
    # 1. Six high-DPI charts
    pngs = sorted(CHARTS_DIR.glob("*.png"))
    assert len(pngs) == 6

    # 2. Excel workbook with live formulas
    wb = openpyxl.load_workbook(EXCEL_FILE, data_only=False)
    assert {"Executive_Summary", "Cohort_&_Segments", "ML_Model_&_ROI", "Scored_Data"}.issubset(set(wb.sheetnames))
    assert str(wb["Executive_Summary"]["B5"].value).startswith("=COUNTA(")
    assert str(wb["Cohort_&_Segments"]["F5"].value).startswith("=SUMIF(")

    # 3. 3-page fintech Power BI .pbip with zero hardcoded paths (supports Legacy report.json & PBIR pages.json)
    pbip_files = list(POWERBI_DIR.glob("*.pbip"))
    assert len(pbip_files) == 1
    pages_json_matches = list(POWERBI_DIR.rglob("pages.json"))
    if pages_json_matches:
        pages_data = json.loads(pages_json_matches[0].read_text(encoding="utf-8"))
        assert len(pages_data["pageOrder"]) == 3
    else:
        report_json = next(POWERBI_DIR.rglob("report.json"))
        rep_data = json.loads(report_json.read_text(encoding="utf-8"))
        assert len(rep_data["sections"]) == 3
    for tmdl in POWERBI_DIR.rglob("*.tmdl"):
        tmdl_text = tmdl.read_text(encoding="utf-8")
        assert HARDCODED_PATH_RE.search(tmdl_text) is None, f"Hardcoded path in {tmdl.name}"
        assert 'Text.TrimEnd(DataFolderPath, "\\/")' not in tmdl_text, f"Invalid 2-char TrimEnd in {tmdl.name}"

    # 4. Executed Jupyter Notebook
    nb = json.loads(NOTEBOOK_FILE.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    assert all(c.get("execution_count") is not None for c in code_cells)
    assert all(len(c.get("outputs", [])) > 0 for c in code_cells)
