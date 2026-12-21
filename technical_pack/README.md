# Technical Pack Index — Telco Customer Churn, Cohort Retention & Revenue-at-Risk

This index maps every reproducible script, read-only SQL query, BI project, Excel workbook, notebook, and automated test in the repository.

## 1. End-to-End Execution Order

```bash
# 1. Deterministic ETL, PII value scan & feature engineering
python technical_pack/clean_data.py

# 2. Modular EDA, accounting reconciliation, HC3 OLS/VIF, Kaplan-Meier & PR-tuned ML
python technical_pack/eda_analysis.py

# 3. Six editorial 300 DPI charts (FinTech palette)
python technical_pack/generate_charts.py

# 4. Multi-tab live-formula Excel executive workbook
python technical_pack/build_excel_workbook.py

# 5. Executed Jupyter Notebook with embedded outputs & plots
python technical_pack/build_and_execute_notebook.py

# 6. Automated pytest suite (row counts, PII, reconciliation, SQL, ML threshold, BI paths)
python -m pytest -v
```

## 2. Deliverable Inventory

| Layer | File Path | Description |
|---|---|---|
| **ETL & Feature Eng.** | `technical_pack/clean_data.py` | Cleans 7,043 records, imputes 11 `tenure=0` blank `TotalCharges` to `0.0`, verifies 0 raw PII, engineers 15 business columns. |
| **Stats & ML Pipeline** | `technical_pack/eda_analysis.py` | Zero-delta reconciliation, Welch + Mann-Whitney U + 95% CIs, HC3 OLS + VIF, Kaplan-Meier survival, 3 ML models with CV PR-curve threshold tuning, active-base scoring & ROI scenarios. |
| **Editorial Charts** | `technical_pack/generate_charts.py` | Generates 6 publication-grade 300 DPI PNG charts in `analysis/charts/`. |
| **Read-Only SQL** | `queries/01_executive_kpi_and_revenue_at_risk.sql` | CTE scorecard reconciling Logo Churn vs. MRR Churn & ARR loss. |
| **Read-Only SQL** | `queries/02_tenure_cohort_retention_survival.sql` | Window functions (`SUM() OVER`, `LAG()`) for cohort retention & cumulative MRR loss. |
| **Read-Only SQL** | `queries/03_segment_pareto_and_window_ranking.sql` | `RANK() OVER` and cumulative Pareto share across `Contract x InternetService`. |
| **Read-Only SQL** | `queries/04_active_customer_risk_prioritization.sql` | `NTILE(10)` & `DENSE_RANK()` CRM outreach queue over retained subscribers. |
| **Excel Workbook** | `analysis/telco_churn_executive_workbook.xlsx` | 4-tab formatted workbook built via `technical_pack/build_excel_workbook.py` with live `SUMIF`/`COUNTIFS` formulas. |
| **Power BI Desktop** | `analysis/powerbi/TelcoRetain_Churn_Analytics.pbip` | 3-page SaaS `.pbip` (`fintech` palette, 2x Retina PNG wallpapers, portable `DataFolderPath` TMDL, zero preview flags). |
| **Power BI Architecture** | `technical_pack/powerbi/POWERBI_ARCHITECTURE_DAX_GUIDE.md` | Star Schema blueprint, portable Power Query (M), production DAX (`DIVIDE`, `VAR ... RETURN`), and Mobile Layout guide. |
| **Executed Notebook** | `notebooks/01_telco_churn_cohort_revenue_at_risk.ipynb` | Fully executed walkthrough notebook with DuckDB SQL outputs, statistical tables, and embedded charts. |
| **Automated QA** | `tests/test_pipeline.py` & `.github/workflows/ci.yml` | 6 `pytest` assertions + GitHub Actions CI pipeline. |
| **Executive Report** | `analysis/EXECUTIVE_REPORT.md` | Zero-code stakeholder report audited against `analysis/state/03_eda_summary.json`. |
| **Audit Log** | `analysis/AUDIT_LOG.md` | Independent QA verification checklist, assumptions log, and audit verdict. |
| **Bangla Walkthrough** | `DEV_WALKTHROUGH.md` | End-to-end Bengali developer walkthrough with technical interview Q&A. |
