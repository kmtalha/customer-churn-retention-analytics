"""
Fresh-Clone-Safe Automated Verification Suite for Telco Churn Analytics.

Passes cleanly both on a fresh git clone (without gitignored analysis/state/*.json)
and after full local pipeline execution.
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
WAREHOUSE_DIR = ROOT / "data" / "warehouse"
CLEANED_CSV = ROOT / "analysis" / "cleaned_data.csv"
BI_READY_CSV = ROOT / "analysis" / "telco_churn_bi_ready.csv"
EDA_SUMMARY_JSON = ROOT / "analysis" / "state" / "03_eda_summary.json"
IMAGES_DIR = ROOT / "images"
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


def test_relational_warehouse_and_cleaning_invariants() -> None:
    df = pd.read_csv(CLEANED_CSV)
    dim_c = pd.read_csv(WAREHOUSE_DIR / "dim_customers.csv")
    dim_s = pd.read_csv(WAREHOUSE_DIR / "dim_subscriptions.csv")
    fact_b = pd.read_csv(WAREHOUSE_DIR / "fact_billing.csv")
    fact_r = pd.read_csv(WAREHOUSE_DIR / "fact_ml_risk_scores.csv")

    for tbl in (df, dim_c, dim_s, fact_b, fact_r):
        assert len(tbl) == 7043
        assert tbl["customer_id"].nunique() == 7043

    assert fact_b["total_charges"].isna().sum() == 0
    assert int(fact_b["total_charges_imputed"].sum()) == 11
    assert (fact_b.loc[fact_b["total_charges_imputed"] == 1, "tenure_months"] == 0).all()
    assert set(dim_s["phone_service"].unique()) == {"Yes", "No"}


def test_zero_raw_pii_across_processed_datasets() -> None:
    paths = [
        CLEANED_CSV,
        BI_READY_CSV,
        WAREHOUSE_DIR / "dim_customers.csv",
        WAREHOUSE_DIR / "dim_subscriptions.csv",
        WAREHOUSE_DIR / "fact_billing.csv",
    ]
    for path in paths:
        raw_text = path.read_text(encoding="utf-8")
        assert EMAIL_RE.search(raw_text) is None, f"Email PII leak in {path.name}"
        assert SSN_RE.search(raw_text) is None, f"SSN PII leak in {path.name}"
        assert PHONE_RE.search(raw_text) is None, f"Phone PII leak in {path.name}"


def test_zero_delta_cross_grain_accounting_reconciliation() -> None:
    df = pd.read_csv(CLEANED_CSV)
    fact_b = pd.read_csv(WAREHOUSE_DIR / "fact_billing.csv")

    total_mrr = float(df["monthly_charges"].sum())
    by_contract = float(df.groupby("contract_type")["monthly_charges"].sum().sum())
    by_cohort = float(df.groupby("tenure_cohort")["monthly_charges"].sum().sum())

    assert abs(total_mrr - 456116.60) < 0.01
    assert abs(total_mrr - by_contract) < 0.001
    assert abs(total_mrr - by_cohort) < 0.001
    assert abs(float(fact_b["mrr_lost"].sum()) - 139130.85) < 0.01
    assert abs(float(fact_b["arr_lost"].sum()) - float(fact_b["mrr_lost"].sum()) * 12.0) < 0.01


def test_multitable_readonly_sql_queries_execute_and_expose_window_cols() -> None:
    sql_files = sorted(QUERIES_DIR.glob("*.sql"))
    assert len(sql_files) == 4
    con = duckdb.connect(":memory:")

    for sf in sql_files:
        text = sf.read_text(encoding="utf-8")
        no_comments = re.sub(r"--[^\n]*", " ", text)
        assert FORBIDDEN_SQL_RE.search(no_comments) is None, f"Mutating SQL detected in {sf.name}"
        assert "JOIN" in no_comments.upper(), f"{sf.name} must perform multi-table relational JOIN"

        local_sql = text.replace("data/warehouse/", WAREHOUSE_DIR.as_posix() + "/")
        res = con.sql(local_sql).df()
        assert len(res) >= 1, f"{sf.name} returned 0 rows"

        if sf.name.startswith("01_"):
            assert int(res.loc[0, "total_customers"]) == 7043
            assert abs(float(res.loc[0, "total_mrr_usd"]) - 456116.60) < 0.01
            assert abs(float(res.loc[0, "churned_mrr_usd"]) - 139130.85) < 0.01
        if sf.name.startswith("04_"):
            assert "risk_decile" in res.columns, "Query 04 must output NTILE(10) risk_decile"
            assert "tier_priority_rank" in res.columns, "Query 04 must output DENSE_RANK() tier_priority_rank"
            assert len(res) == 50


def test_calibrated_scores_and_two_tier_threshold_consistency() -> None:
    bi_df = pd.read_csv(BI_READY_CSV)
    active = bi_df[bi_df["churn_flag"] == 0]

    assert bi_df["calibrated_churn_prob"].between(0.0, 1.0).all()
    t1 = active[active["intervention_tier"] == "Tier 1: High Risk (Call)"]
    t2 = active[active["intervention_tier"] == "Tier 2: Elevated (Email)"]
    t3 = active[active["intervention_tier"] == "Tier 3: Low Risk (Monitor)"]

    assert len(t1) > 0 and len(t2) > 0 and len(t3) > 0
    assert (t1["calibrated_churn_prob"] >= 0.50).all()
    assert (t2["calibrated_churn_prob"] < 0.50).all()
    assert t2["calibrated_churn_prob"].min() > t3["calibrated_churn_prob"].max()

    # Verify optional state JSON when present (e.g., after local eda_analysis.py run)
    if EDA_SUMMARY_JSON.exists():
        summary = json.loads(EDA_SUMMARY_JSON.read_text(encoding="utf-8"))
        pred = summary["predictive_metrics"]
        champ = next(m for m in pred["model_comparison"] if m["model"] == pred["champion_model"])
        assert champ["pr_tuned_threshold"] < 0.5
        assert champ["tuned_recall"] > champ["default_recall"] + 0.15
        assert champ["brier_score"] < 0.15
        assert champ["calibration_ece"] < 0.025


def test_powerbi_star_schema_curated_measures_and_portability() -> None:
    assert not (ROOT / "src" / "render_dashboard_previews.py").exists(), "Fake mockup preview script must not exist"

    pbip_files = list(POWERBI_DIR.glob("*.pbip"))
    assert len(pbip_files) == 1

    pages_json_matches = list(POWERBI_DIR.rglob("pages.json"))
    if pages_json_matches:
        assert len(json.loads(pages_json_matches[0].read_text(encoding="utf-8"))["pageOrder"]) == 3
    else:
        report_json = next(POWERBI_DIR.rglob("report.json"))
        assert len(json.loads(report_json.read_text(encoding="utf-8"))["sections"]) == 3

    sm_def = POWERBI_DIR / "TelcoRetain_Churn_Analytics.SemanticModel" / "definition"
    tables_dir = sm_def / "tables"
    for tbl_file in ("FactBilling.tmdl", "DimCustomers.tmdl", "DimSubscriptions.tmdl"):
        assert (tables_dir / tbl_file).exists(), f"Missing Star Schema table {tbl_file}"

    rel_text = (sm_def / "relationships.tmdl").read_text(encoding="utf-8")
    assert "FactBilling.customer_id" in rel_text
    assert "DimCustomers.customer_id" in rel_text
    assert "DimSubscriptions.customer_id" in rel_text

    fact_tmdl = (tables_dir / "FactBilling.tmdl").read_text(encoding="utf-8")
    assert "Total Addon Count" not in fact_tmdl
    assert "Avg Annual Revenue Run Rate" not in fact_tmdl
    assert 'Text.TrimEnd(DataFolderPath, {"\\", "/"})' in fact_tmdl

    for tmdl in POWERBI_DIR.rglob("*.tmdl"):
        tmdl_text = tmdl.read_text(encoding="utf-8")
        assert HARDCODED_PATH_RE.search(tmdl_text) is None
        assert 'Text.TrimEnd(DataFolderPath, "\\/")' not in tmdl_text


def test_charts_previews_excel_and_executed_notebook() -> None:
    all_pngs = sorted(p.name for p in IMAGES_DIR.glob("*.png"))
    analytical = [f for f in all_pngs if not f.startswith("dashboard_")]
    dashboards = [f for f in all_pngs if f.startswith("dashboard_")]
    assert len(analytical) == 6
    assert len(dashboards) == 3

    wb = openpyxl.load_workbook(EXCEL_FILE, data_only=False)
    assert {"Executive_Summary", "Cohort_&_Segments", "ML_Calibration_ROI", "Scored_Data"}.issubset(set(wb.sheetnames))
    assert str(wb["Executive_Summary"]["B5"].value).startswith("=COUNTA(")
    assert str(wb["Cohort_&_Segments"]["F5"].value).startswith("=SUMIF(")

    nb = json.loads(NOTEBOOK_FILE.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    assert all(c.get("execution_count") is not None for c in code_cells)
    assert all(len(c.get("outputs", [])) > 0 for c in code_cells)
