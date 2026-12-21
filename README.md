# Telco Customer Churn, Cohort Retention & Revenue-at-Risk Analytics

![CI](https://github.com/kmtalha/customer-churn-retention-analytics/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-064E3B?style=flat-square&logo=python&logoColor=white)
![DuckDB SQL](https://img.shields.io/badge/SQL-DuckDB%20CTE%20%26%20Windows-059669?style=flat-square)
![Power BI](https://img.shields.io/badge/Power%20BI-3--Page%20SaaS%20.pbip%20(FinTech)-10B981?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/ML-PR--Curve%20Threshold%20Tuning-0D9488?style=flat-square)
![Pytest](https://img.shields.io/badge/Tests-6%2F6%20Pytest%20PASS-059669?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-064E3B?style=flat-square)

An end-to-end, production-grade **Customer Churn, Cohort Survival & Revenue-at-Risk** analytics portfolio project built on **7,043** telecom subscribers (**$5.47M ARR**). The project pairs **read-only analytical SQL (CTEs & Window Functions)**, **statistician-grade confounding control (HC3 OLS + VIF)**, **PR-curve threshold-tuned Machine Learning**, a **3-page SaaS Power BI Desktop project (`.pbip`, FinTech palette)**, a **live-formula Excel executive workbook**, an **executed Jupyter Notebook**, and **automated CI / `pytest` QA verification**.

---

## Executive Snapshot (Verified Numbers)

| Metric | Value | Key Takeaway |
|---|---:|---|
| **Logo Churn vs. MRR Churn** | **26.54%** vs. **30.50%** | Revenue churn outpaces logo churn by **+3.96 pp** because churned accounts pay **+$13.18/mo** more ($74.44 vs. $61.27). |
| **Annualized Revenue Lost** | **$1,669,570.20 ARR** | **$139,130.85/mo** MRR lost; **72.22%** comes from a single segment (*Month-to-month Fiber Optic*). |
| **Onboarding Cliff (0–6m)** | **52.94% churn** | **39.81%** of all churn occurs before Month 6; Month-to-month KM survival drops to **70.31%** at 12m. |
| **Confounding Discovery (HC3 OLS)** | **Price p = 0.133 (n.s.)** | `MonthlyCharges` (VIF = **9.19**) loses significance once service mix is controlled; **Fiber Optic (+11.79 pp)** and **Electronic Check (+9.72 pp)** are the real independent drivers. |
| **Champion ML Model** | **HistGradientBoosting** | **0.6560 PR-AUC**, **0.8423 ROC-AUC**, **2.94x Top-Decile Lift**. PR-curve tuning (**0.3452** threshold) boosts Recall from **52.67% → 70.32%** (F1 **62.32%**). |
| **Active High-Risk ROI** | **$46.6K–$77.7K ARR** | **530** active High-Risk subscribers hold **$488.4K** gross ARR (**$310.9K** expected loss); a **20%** save rate recovers **$62,176.81/yr**. |

---

## Visual Storyboard (6 High-DPI Charts)

### 1. Revenue Churn Outpaces Logo Churn & Concentrates in Month-to-Month Fiber
![Logo vs MRR Churn and Segment Pareto](analysis/charts/01_logo_vs_mrr_churn_pareto.png)

### 2. Onboarding Cliff & Contract Kaplan-Meier Survival Curves
![Cohort Survival and Kaplan-Meier Curves](analysis/charts/02_cohort_survival_kaplan_meier.png)

### 3. Multivariate HC3 OLS & VIF Confounding Audit
![HC3 Multivariate Confounding Drivers](analysis/charts/03_hc3_confounding_drivers.png)

### 4. Product Stickiness (Security + Tech Support) & Billing Friction Levers
![Security Support Bundle and Payment Method Risk](analysis/charts/04_security_support_and_payment_risk.png)

### 5. PR-Curve Threshold Tuning & Holdout Permutation Importance
![ML PR-Curve Threshold Tuning and Permutation Importance](analysis/charts/05_ml_pr_curve_threshold_tuning.png)

### 6. Active Retained Customer Risk Exposure & Retention ROI Simulation
![Active Revenue at Risk and Retention ROI](analysis/charts/06_active_revenue_at_risk_roi.png)

---

## Portfolio Deliverables & Repository Structure

```text
customer-churn-retention-analytics/
├── .github/workflows/ci.yml                              # Automated GitHub Actions CI pipeline
├── queries/                                              # Commented, strictly read-only DuckDB/ANSI SQL
│   ├── 01_executive_kpi_and_revenue_at_risk.sql          # CTE scorecard & Logo vs. MRR reconciliation
│   ├── 02_tenure_cohort_retention_survival.sql           # Window functions (SUM OVER, LAG) cohort survival
│   ├── 03_segment_pareto_and_window_ranking.sql          # RANK() & cumulative Pareto MRR concentration
│   └── 04_active_customer_risk_prioritization.sql        # NTILE(10) & DENSE_RANK() active CRM queue
├── notebooks/
│   └── 01_telco_churn_cohort_revenue_at_risk.ipynb       # Executed notebook with SQL outputs & embedded plots
├── analysis/
│   ├── EXECUTIVE_REPORT.md                               # Zero-code stakeholder report (100% audited)
│   ├── AUDIT_LOG.md                                      # Independent QA audit log & assumptions register
│   ├── charts/                                           # 6 high-DPI charts (300 DPI, FinTech palette)
│   ├── telco_churn_executive_workbook.xlsx               # Multi-tab formatted Excel workbook (live formulas)
│   └── powerbi/                                          # 3-page SaaS Power BI Desktop project (.pbip)
│       ├── TelcoRetain_Churn_Analytics.pbip              # Opens directly in Power BI Desktop (zero preview flags)
│       ├── TelcoRetain_Churn_Analytics.SemanticModel/    # Portable TMDL model (DataFolderPath parameter)
│       ├── TelcoRetain_Churn_Analytics.Report/           # 2x Retina PNG SaaS wallpapers + clickable sidebar nav
│       └── HOW_TO_OPEN_IN_POWER_BI.md                    # 1-minute local setup instructions
├── technical_pack/
│   ├── clean_data.py                                     # Deterministic ETL, PII scan & feature engineering
│   ├── eda_analysis.py                                   # Modular EDA, HC3 OLS/VIF, Kaplan-Meier & ML
│   ├── generate_charts.py                                # Reproducible 6-chart matplotlib generator
│   ├── build_excel_workbook.py                           # openpyxl live-formula workbook builder
│   ├── build_and_execute_notebook.py                     # Programmatic Jupyter Notebook executor
│   ├── powerbi/POWERBI_ARCHITECTURE_DAX_GUIDE.md         # Star Schema, M query, production DAX & Mobile guide
│   └── README.md                                         # Technical pack runbook
├── tests/
│   └── test_pipeline.py                                  # 6 pytest checks (rows, PII, reconciliation, SQL, ML, BI)
├── DEV_WALKTHROUGH.md                                    # Detailed Bengali developer walkthrough & Interview Q&A
├── LICENSE                                               # MIT License
├── requirements.txt                                      # Pinned Python dependencies
└── README.md                                             # This portfolio overview
```

---

## 3-Page SaaS Power BI Desktop Project (`.pbip`, FinTech Palette)

- **Page 1 — Executive Overview:** 4 KPI cards (`Total MRR`, `MRR Churn Rate`, `Churned ARR`, `Active High-Risk ARR`), Tenure Cohort Combo Chart, Payment Method Churned ARR Bar Chart, and Contract Type horizontal tile slicer.
- **Page 2 — Cohort & Drivers:** Security/Support Bundle Portfolio Scatter Plot, Internet Service Churned MRR Donut, and Tenure Cohort Retention Scorecard Matrix.
- **Page 3 — ML Revenue at Risk:** Active High-Risk ARR by Contract Bar Chart, ML Risk Tier Donut, Charge Tier Combo Chart, and Risk Tier Exposure Scorecard Matrix.
- **Zero Hardcoded Paths:** Uses a portable Power Query `DataFolderPath` parameter inside `expressions.tmdl` — open `analysis/powerbi/TelcoRetain_Churn_Analytics.pbip`, set `DataFolderPath` once, and click **Refresh**.

---

## Quickstart & Verification

1. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` (IBM / Kaggle `blastchar/telco-customer-churn`) inside `data/`.
2. Install dependencies and run the full pipeline:

```bash
pip install -r requirements.txt
python technical_pack/clean_data.py
python technical_pack/eda_analysis.py
python technical_pack/generate_charts.py
python technical_pack/build_excel_workbook.py
python technical_pack/build_and_execute_notebook.py
pytest -v
```

---

## Suggested GitHub Repository Topics
`customer-churn` · `cohort-retention` · `revenue-at-risk` · `survival-analysis` · `power-bi-pbip` · `duckdb-sql` · `scikit-learn` · `threshold-tuning` · `data-analytics-portfolio` · `executive-dashboard`

> Looking for a complete Bengali technical walkthrough with Data Analyst / Data Scientist interview Q&A? Read [DEV_WALKTHROUGH.md](DEV_WALKTHROUGH.md).

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
