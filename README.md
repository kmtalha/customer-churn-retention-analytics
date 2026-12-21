# Telco Customer Churn, Cohort Retention & Revenue-at-Risk Analytics

![CI](https://github.com/kmtalha/customer-churn-retention-analytics/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-064E3B?style=flat-square&logo=python&logoColor=white)
![DuckDB SQL](https://img.shields.io/badge/SQL-Star%20Schema%20JOINs%20%26%20Windows-059669?style=flat-square)
![Power BI](https://img.shields.io/badge/Power%20BI-3--Page%20SaaS%20.pbip%20(FinTech)-10B981?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/ML-Calibrated%20PR--Tuned%20HGB-0D9488?style=flat-square)
![Pytest](https://img.shields.io/badge/Tests-Fresh--Clone%20Pytest%20PASS-059669?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-064E3B?style=flat-square)

An end-to-end **Customer Churn, Cohort Survival & Revenue-at-Risk** analytics project built on **7,043** telecom subscribers (**$5.47M ARR**). The project combines **multi-table relational DuckDB SQL (`INNER JOIN`s, CTEs & Window Functions)**, **Multivariate Logistic Regression vs. HC3 LPM confounding diagnostics**, **probability-calibrated & PR-curve threshold-tuned Machine Learning**, a **Net ROI sensitivity model accounting for False Positive offer leakage**, a **3-page SaaS Power BI Desktop project (`.pbip`, FinTech palette)**, a **live-formula Excel workbook**, an **executed Jupyter Notebook**, and **fresh-clone `pytest` CI verification**.

---

## Executive Snapshot (Verified Numbers)

| Metric | Value | Key Takeaway |
|---|---:|---|
| **Logo Churn vs. MRR Churn** | **26.54%** vs. **30.50%** | Revenue churn outpaces logo churn by **+3.96 pp** because churned accounts pay **+$13.18/mo** more ($74.44 vs. $61.27). |
| **Annualized Revenue Lost** | **$1,669,570.20 ARR** | **$139,130.85/mo** MRR lost; **72.22%** stems from one segment (*Month-to-month Fiber Optic*). |
| **Onboarding Cliff (0–6m)** | **52.94% churn** | **39.81%** of all churn occurs before Month 6; Month-to-month KM survival drops to **70.31%** at 12m. |
| **Logit vs. LPM & VIF Audit** | **Logit Pseudo-R² 0.275** | HC3 LPM produces **1,075** negative out-of-bounds predictions (**15.26%**). Bounded Logit confirms **Two-Year (-18.33 pp, OR 0.26)**, **Fiber (+6.94 pp, OR 1.66)**, and **E-Check (+5.26 pp, OR 1.47)**. High `MonthlyCharges` collinearity (**VIF = 9.19**) requires a controlled pricing A/B test to isolate pure price elasticity. |
| **Calibrated Champion ML** | **Sigmoid-Calibrated HGB** | **0.6551 PR-AUC**, **0.8437 ROC-AUC**, **0.1359 Brier**, **0.0135 ECE** (45% calibration error drop). PR-curve tuning (**0.3397**) boosts Recall **49.73% → 72.99%** (F1 **63.12%**). |
| **2-Tier Net ROI (After Costs)** | **$27.3K–$94.6K Net ARR** | **1,026** actionable active accounts (**488** Tier 1 Call + **538** Tier 2 Email) deliver **135.9%–397.9% Net ROI** (**$72.1K** base case at 20% save) after deducting outreach, TP save offers, and **$6,216.30** in 30% FP offer leakage. |

---

## 3-Page SaaS Power BI Desktop Dashboard (`.pbip`, FinTech Palette)

Built with 9 curated DAX measures (`DIVIDE`, `AVERAGE`, `SUM`, `COUNTROWS`), 2x Retina canvas wallpapers, clickable sidebar navigation, and a portable `DataFolderPath` Power Query parameter (zero hardcoded local paths).

### Page 1 — Executive Overview
![Power BI Dashboard Page 1 Executive Overview](images/dashboard_page1_overview.png)

### Page 2 — Cohort & Drivers Deep Dive
![Power BI Dashboard Page 2 Cohort and Drivers](images/dashboard_page2_cohort.png)

### Page 3 — ML Revenue at Risk & 2-Tier Intervention Exposure
![Power BI Dashboard Page 3 ML Revenue at Risk](images/dashboard_page3_ml_risk.png)

---

## Analytical Deep Dive (6 High-DPI Charts)

### 1. Revenue Churn Outpaces Logo Churn & Concentrates in Month-to-Month Fiber
![Logo vs MRR Churn and Segment Pareto](images/01_logo_vs_mrr_churn_pareto.png)

### 2. Onboarding Cliff & Contract Kaplan-Meier Survival Curves
![Cohort Survival and Kaplan-Meier Curves](images/02_cohort_survival_kaplan_meier.png)

### 3. Multivariate Logistic Regression vs. HC3 LPM & Multicollinearity Audit
![Multivariate Logit vs HC3 LPM Confounding Audit](images/03_lpm_vs_logit_confounding_audit.png)

### 4. Product Stickiness (Security + Tech Support) & Billing Friction Levers
![Security Support Bundle and Payment Method Risk](images/04_security_support_and_payment_risk.png)

### 5. PR-Curve Threshold Tuning & Sigmoid Calibration Reliability Curve
![ML PR-Curve Threshold Tuning and Calibration](images/05_ml_pr_curve_and_calibration.png)

### 6. Explicit 2-Tier Active Policy & Net ROI Sensitivity (After TP + FP Costs)
![Two-Tier Policy Exposure and Net ROI Sensitivity](images/06_two_tier_policy_net_roi.png)

---

## Repository Structure

```text
customer-churn-retention-analytics/
├── .github/workflows/ci.yml                              # Automated GitHub Actions CI pipeline
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv              # Source IBM Telco subscriber snapshot (7,043 rows)
│   └── warehouse/                                        # Normalized relational tables for multi-table SQL
│       ├── dim_customers.csv
│       ├── dim_subscriptions.csv
│       ├── fact_billing.csv
│       └── fact_ml_risk_scores.csv
├── queries/                                              # Commented, strictly read-only multi-table DuckDB SQL
│   ├── 01_executive_kpi_and_revenue_at_risk.sql          # 3-table JOIN CTE scorecard (Logo vs. MRR churn)
│   ├── 02_tenure_cohort_retention_survival.sql           # 3-table JOIN + Window Functions (SUM OVER, LAG)
│   ├── 03_segment_pareto_and_window_ranking.sql          # 2-table JOIN + RANK() & cumulative Pareto curve
│   └── 04_active_customer_risk_prioritization.sql        # 4-table JOIN + NTILE(10) risk_decile & DENSE_RANK()
├── src/
│   ├── clean_data.py                                     # Deterministic ETL, PII scan & star-schema normalization
│   ├── eda_analysis.py                                   # LPM vs. Logit, calibrated ML, PR tuning & Net ROI
│   ├── generate_charts.py                                # Reproducible 6-chart matplotlib generator (300 DPI)
│   ├── render_dashboard_previews.py                      # Renders 3 Power BI page previews onto 2x Retina canvases
│   ├── build_excel_workbook.py                           # openpyxl 4-tab live-formula workbook builder
│   └── build_and_execute_notebook.py                     # Programmatic Jupyter Notebook executor
├── notebooks/
│   └── 01_telco_churn_cohort_revenue_at_risk.ipynb       # Executed notebook with SQL outputs & embedded plots
├── reports/
│   ├── EXECUTIVE_REPORT.md                               # Zero-code stakeholder executive report
│   ├── AUDIT_LOG.md                                      # Data quality & QA verification log
│   └── POWERBI_ARCHITECTURE_DAX_GUIDE.md                 # Star Schema, portable M query, DAX & Mobile guide
├── images/                                               # 6 high-DPI charts + 3 Power BI dashboard previews
├── analysis/
│   ├── telco_churn_executive_workbook.xlsx               # Multi-tab formatted Excel workbook (live formulas)
│   ├── telco_churn_bi_ready.csv                          # Scored BI-ready dataset (7,043 rows)
│   ├── dashboard_spec.json                               # Power BI layout & curated DAX specification
│   └── powerbi/                                          # 3-page SaaS Power BI Desktop project (.pbip)
│       ├── TelcoRetain_Churn_Analytics.pbip
│       ├── TelcoRetain_Churn_Analytics.SemanticModel/    # Curated TMDL model (9 DAX measures, DataFolderPath)
│       ├── TelcoRetain_Churn_Analytics.Report/           # PBIR-Legacy report + 2x Retina SaaS wallpapers
│       └── HOW_TO_OPEN_IN_POWER_BI.md
├── tests/
│   └── test_pipeline.py                                  # Fresh-clone-safe pytest verification suite
├── LICENSE                                               # MIT License
├── requirements.txt                                      # Python dependencies
└── README.md
```

---

## Quickstart & Verification

```bash
pip install -r requirements.txt

# Run full reproducible pipeline
python src/clean_data.py
python src/eda_analysis.py
python src/generate_charts.py
python src/build_excel_workbook.py
python src/render_dashboard_previews.py
python src/build_and_execute_notebook.py

# Run fresh-clone-safe test suite
pytest -v
```

To open the Power BI project locally, open `analysis/powerbi/TelcoRetain_Churn_Analytics.pbip` in **Power BI Desktop**, set **Home → Transform data → Edit parameters → `DataFolderPath`** to your local `analysis` folder, and click **Refresh**.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
