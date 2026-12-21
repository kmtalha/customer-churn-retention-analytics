# Telco Customer Churn, Cohort Retention & Revenue-at-Risk — Executive Report

## 1. Executive Summary & Headline KPIs

An end-to-end subscriber retention audit across **7,043** telecom accounts (**$456,116.60** monthly recurring revenue; **$5,473,399.20** annualized revenue run-rate) shows that **revenue churn outpaces customer logo churn by +3.96 percentage points**. While **26.54%** of subscribers churned (**1,869** lost vs. **5,174** retained), they represented **30.50%** of portfolio MRR (**$139,130.85/month** or **$1,669,570.20/year** in lost ARR).

| Executive KPI | Verified Value | Business Context |
|---|---:|---|
| Total Subscribers | 7,043 | Zero duplicates; 11 tenure-zero accounts preserved |
| Logo Churn Rate / Retention Rate | 26.54% / 73.46% | 1,869 churned vs. 5,174 retained active accounts |
| Total Portfolio MRR / ARR | $456,116.60 / $5,473,399.20 | Reconciled across relational tables (0.00 delta) |
| Churned MRR / Churned ARR | $139,130.85 / $1,669,570.20 | 30.50% MRR churn (+3.96 pp above logo churn) |
| Average Monthly Charge (Churned vs. Retained) | $74.44 vs. $61.27 | Churned accounts pay +$13.18/mo more (p < 0.0001) |
| Median Tenure (Churned vs. Retained) | 10.0 vs. 38.0 months | Churned subscribers average -19.59 months vs. retained |
| Actionable Active Cohort (PR-Tuned ≥ 0.3397) | 1,026 accounts ($921,865.80 ARR) | Calibrated expected loss: $473,262.73/yr |
| Base-Case Net ARR Recovery (20% Save Rate) | $72,122.45 Net ARR (320.1% ROI) | After $22,530.10 total outreach + TP/FP offer cost |

---

## 2. Key Findings & Statistical Root Causes

### Finding 1 — Severe Pareto Concentration in Month-to-Month Fiber Optic Subscribers
Revenue leakage is heavily concentrated in flexible contracts. **Month-to-month contracts** (**3,875** customers; **55.02%** of accounts) churn at **42.71%** compared to **11.27%** on One-year contracts and **2.83%** on Two-year contracts (a **+39.88 pp** gap between Month-to-month and Two-year, confidence bounds **38.13** to **41.62 pp**, p < 0.0001), accounting for **86.86%** of all churned MRR (**$120,847.10/month**; **$1,450,165.20/year**).

Intersecting contract type with internet tier isolates one dominant danger zone: **Month-to-month Fiber Optic** accounts (**2,128** customers, **30.21%** of the base) churn at **54.61%** and drive **72.22%** of total MRR loss (**$100,482.00/month**; **$1,205,784.00/year**).

![Logo vs MRR Churn and Segment Pareto](../images/01_logo_vs_mrr_churn_pareto.png)

### Finding 2 — Early-Lifecycle Onboarding Cliff & Contract Survival Divergence
Cohort survival analysis shows attrition is sharply front-loaded during initial onboarding:
- The `0-6m` cohort (**1,481** accounts) experiences **52.94%** logo churn and **61.55%** MRR churn, representing **35.86%** of all lost MRR (**$49,896.10/month**; **$598,753.20/year**).
- Churn falls monotonically across older cohorts: **35.89%** in `7-12m`, **28.71%** in `13-24m`, **20.39%** in `25-48m`, and **9.51%** in `49-72m`.
- Empirical Kaplan-Meier survival curves show Month-to-month retention dropping to **70.31%** by Month **12**, **58.59%** by Month **24**, and **49.11%** by Month **36**, whereas One-year contracts maintain **99.08%** survival at Month **12** (**95.93%** at Month **36**) and Two-year contracts maintain **100.0%** through Month **24** (**93.57%** at Month **72**).

![Tenure Cohort Retention and Kaplan-Meier Survival](../images/02_cohort_survival_kaplan_meier.png)

### Finding 3 — Multivariate Logistic Regression vs. HC3 LPM & Multicollinearity Audit
Univariate testing confirms churned accounts pay **+$13.18/month** more on average (confidence bounds **+$11.77** to **+$14.58**, Welch t = **18.408**, Mann-Whitney p < 0.0001; median **$79.65** vs. **$64.43**). To evaluate independent associations without unbounded linear artifacts, we benchmarked **Multivariate Logistic Regression (MLE, McFadden Pseudo-R² = 0.2750, log-likelihood = -2,954.36)** alongside an **HC3 Linear Probability Model (R² = 0.2737, n = 7,043)**:

- **LPM Out-of-Bounds Diagnostic:** The HC3 LPM generates **1,075** impossible negative predicted probabilities (**15.26%** of observations; **0** above 1), compressing the estimated Two-year contract protection to **-6.10 pp** versus **-18.33 pp** Average Marginal Effect (AME) in the bounded Logistic Regression (**OR = 0.262**, bounds **0.186** to **0.368**, p < 0.0001). We therefore rely on **Multivariate Logistic Regression** as our primary explanatory model.
- **Structural Multicollinearity (`MonthlyCharges` VIF = 9.19):** Including cumulative lifetime billing causes severe multicollinearity (**VIF = 9.51**), so it was excluded. Even after removing lifetime billing, `MonthlyCharges` retains **VIF = 9.19** because pricing is structurally determined by Fiber Optic and add-on plans. Under LPM, `MonthlyCharges` appears insignificant (**+0.067 pp**, **p = 0.1326**), whereas under bounded Logistic Regression it shows a small positive association (**+0.150 pp** per dollar, **OR = 1.011**, bounds **1.005** to **1.018**, **p = 0.0008**). Because of this **9.19** VIF collinearity, **observational data cannot cleanly separate pure price elasticity from Fiber Optic service quality** — a **controlled pricing A/B test** is required before making across-the-board rate cuts.
- **Robust Operational Drivers (Bounded Logit AME & Odds Ratios, p < 0.001):**
  - **Churn risk accelerators:** Fiber Optic service (**+6.94 pp** AME, **OR = 1.661** vs. DSL; LPM **+11.79 pp**), Electronic Check payment (**+5.26 pp** AME, **OR = 1.469**; LPM **+9.72 pp**), Paperless Billing (**+5.06 pp** AME, **OR = 1.447**), and Senior Citizen status (**+3.43 pp** AME, **OR = 1.285**).
  - **Retention protectors:** Two-year contract (**-18.33 pp** AME, **OR = 0.262**), One-year contract (**-9.07 pp** AME, **OR = 0.516**), Online Security (**-6.22 pp** AME, **OR = 0.635**), Tech Support (**-5.31 pp** AME, **OR = 0.678**), and each additional month of tenure (**-0.43 pp** AME, **OR = 0.969**).

![Multivariate Logit vs HC3 LPM Confounding Audit](../images/03_lpm_vs_logit_confounding_audit.png)

### Finding 4 — Product Stickiness & Billing Friction Are Immediate Operational Levers
- **Security + Tech Support Stickiness:** Internet subscribers with **Neither** Online Security nor Tech Support (**2,553** accounts) churn at **48.96%**, generating **68.39%** of total lost MRR (**$95,152.55/month**). Adopting **Both** services (**1,099** accounts) lowers churn to **9.01%** — a **39.95 pp** difference (confidence bounds **37.38** to **42.53 pp**, p < 0.0001).
- **Billing Friction:** **Electronic Check** payers (**2,365** accounts) churn at **45.29%** compared to **15.98%** across Autopay accounts (**16.71%** Bank Transfer Auto; **15.24%** Credit Card Auto) — a **+29.30 pp** gap (confidence bounds **26.91** to **31.69 pp**). Electronic Check alone drives **60.58%** of all churned MRR (**$84,288.75/month**; **$1,011,465.00/year**).

![Security Support Bundle and Payment Friction Risk](../images/04_security_support_and_payment_risk.png)

### Finding 5 — Calibrated ML Scoring (Brier Score, ECE & PR-Curve Threshold Tuning)
Four models were benchmarked on an identical stratified holdout split (**5,634** train / **1,409** test; **26.54%** positive rate), with probability cutoffs tuned strictly via out-of-fold cross-validation Precision-Recall curves and calibrated via 5-fold sigmoid calibration:

| Model | PR-AUC | ROC-AUC | Brier Score | Calibration ECE | PR-Tuned Cutoff | Default 0.50 Recall | Tuned Recall | Tuned F1 | Top-Decile Lift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Calibrated HGB (Champion)** | **0.6551** | **0.8437** | **0.1359** | **0.0135** | **0.3397** | 49.73% | **72.99%** | **63.12%** | 2.86x |
| Raw HistGradientBoosting | 0.6560 | 0.8423 | 0.1362 | 0.0244 | 0.3452 | 52.67% | 70.32% | 62.32% | 2.94x |
| RandomForest | 0.6348 | 0.8374 | 0.1394 | 0.0292 | 0.3467 | 50.80% | 71.39% | 62.09% | 2.73x |
| LogisticRegression Baseline | 0.6297 | 0.8391 | 0.1392 | 0.0244 | 0.3249 | 54.55% | 71.39% | 61.17% | 2.73x |

- **Why Calibrated HGB Wins for Financial Expected-Loss Scoring:** Sigmoid calibration improves **ROC-AUC** (**0.8437**), improves **Brier Score** (**0.1359** vs. **0.1362**), and cuts **Expected Calibration Error (ECE)** from **0.0244** to **0.0135**, ensuring predicted churn probabilities accurately reflect realized churn rates when computing `ARR × Probability`.
- **Threshold Tuning Impact:** Replacing the naive **0.50** cutoff with the CV PR-tuned **0.3397** cutoff lifts Recall from **49.73%** to **72.99%** (**55.60%** precision) and lifts F1 from **57.23%** to **63.12%**, while top-decile accounts churn at **75.89%** (**2.86x** lift) and top **20%** capture **50.27%** of all churn events.

![ML PR-Curve Threshold Tuning and Calibration Reliability](../images/05_ml_pr_curve_and_calibration.png)

### Finding 6 — Explicit 2-Tier Intervention Policy & Net ROI Sensitivity (After TP + FP Costs)
Rather than silently overriding the PR-tuned threshold, all **5,174** currently active retained subscribers are routed through a transparent **2-tier policy** aligned directly to the **0.3397** cutoff:

- **Tier 1 — High Risk (`p >= 0.50`, Human Retention Call):** **488** active accounts (**9.43%** of active base; **61.69%** avg risk; **301.0** expected True Positives vs. **187.0** expected False Positives; **$447,586.80** gross ARR; **$277,741.19** calibrated expected ARR loss). Cost assumptions: **$20.00** human outreach per contacted account + **$60.00** retention offer per redemption.
- **Tier 2 — Elevated Risk (`0.3397 <= p < 0.50`, Automated Email Campaign):** **538** active accounts (**10.40%** of active base; **41.14%** avg risk; **221.3** expected True Positives vs. **316.7** expected False Positives; **$474,279.00** gross ARR; **$195,521.54** calibrated expected ARR loss). Cost assumptions: **$3.00** automated outreach per account + **$30.00** digital offer per redemption.
- **Tier 3 — Low Risk (`p < 0.3397`, Monitor Only):** **4,148** active accounts (**80.17%** of active base; **10.48%** avg risk) — excluded from paid outreach to protect campaign margin.
- **False Positive Leakage Accounting:** Assuming **30.0%** of contacted False Positives also redeem the discount offer creates **$6,216.30** in FP offer leakage cost, which is explicitly subtracted alongside outreach and True Positive save costs below:

| Assumed Save Rate | Tier 1 Net ARR ($) | Tier 2 Net ARR ($) | Combined Gross Saved ($) | Total Cost (Outreach + TP/FP) | Combined Net ARR ($) | Combined Net ROI (%) |
|---:|---:|---:|---:|---:|---:|---:|
| **10%** (Stress) | $12,842.12 | $14,423.95 | $47,326.27 | $20,060.20 | **$27,266.07** | **135.9%** |
| **15%** (Conservative) | $25,826.18 | $23,868.08 | $70,989.41 | $21,295.15 | **$49,694.26** | **233.4%** |
| **20%** (Base Case) | $38,810.24 | $33,312.21 | $94,652.55 | $22,530.10 | **$72,122.45** | **320.1%** |
| **25%** (Stretch) | $51,794.30 | $42,756.34 | $118,315.68 | $23,765.05 | **$94,550.63** | **397.9%** |

![Two-Tier Policy Exposure and Net ROI Sensitivity](../images/06_two_tier_policy_net_roi.png)

---

## 3. Data Limitations, Feature Timing & Analytical Caveats

1. **Cross-Sectional Snapshot & Right-Censoring:** The source data covers **0** to **72** months of tenure without calendar signup dates. Eleven new accounts at tenure **0** had blank lifetime charges (imputed to **0.0** to preserve new-signup records) and **0.0%** observed churn due to incomplete first billing cycles. Matured-cohort checks confirm churn falls from **54.27%** under **6** months (**1,371** accounts; **39.81%** of all churn) to **19.83%** among matured `6m+` accounts (**5,672**) and **17.49%** among matured `12m+` accounts (**4,974**).
2. **Feature Timing Classification:** The ML model is an **active-account snapshot risk model** built strictly on observable pre-renewal state (`tenure`, contract, billing, services). Post-event revenue loss fields and collinear lifetime charges were excluded. Because tenure is included, the model supports ongoing CRM retention prioritization rather than day-zero signup scoring.
3. **Observational Collinearity vs. Causal Pricing Elasticity:** High `MonthlyCharges` collinearity (**VIF = 9.19**) prevents observational regression from separating pure price sensitivity from Fiber Optic service experience. Any pricing intervention should be validated via randomized A/B holdout testing.
4. **PII Governance:** Automated value-level scanning verified zero raw emails, telephone numbers, or SSNs across all **7,043** records; boolean phone subscription flags were preserved intact.

---

## 4. Concrete, Data-Backed Business Recommendations

| Priority | Action | Accountable Owner | Target Segment | Expected Business Impact |
|---|---|---|---|---|
| **P1** | **Deploy the 2-Tier PR-Aligned Retention Queue:** Route **488** Tier 1 accounts (`p >= 0.50`) to human retention specialists (**$20** call + **$60** annual-upgrade bundle) and **538** Tier 2 accounts (`0.3397–0.50`) to automated email offers (**$3** outreach + **$30** credit), while excluding **4,148** Low-Risk accounts. | VP of Retention & Lifecycle CRM | **1,026** actionable active accounts (**$921,865.80** gross ARR; **$473,262.73** expected loss) | Delivers **$27,266.07–$94,550.63** Net ARR (**135.9%–397.9%** Net ROI) after all outreach and **$6,216.30** FP offer-leakage costs (**$72,122.45** Net ARR at **20%** save). |
| **P2** | **Bundle Online Security + Tech Support Into Fiber Tiers:** Shift Security and Tech Support from optional add-ons into standard introductory Fiber bundles during the `0-6m` onboarding window. | Product Marketing & Packaging | Internet subscribers with neither add-on (**2,553** base at **48.96%** churn) | Bounded Logit links Online Security (**-6.22 pp**, **OR = 0.635**) and Tech Support (**-5.31 pp**, **OR = 0.678**) to substantial churn reduction, narrowing the **39.95 pp** unbundled gap. |
| **P3** | **Launch an Electronic Check → Autopay Migration Campaign:** Embed one-click autopay enrollment nudges at billing confirmation for Electronic Check payers. | Billing Operations & Digital Payments | Electronic Check accounts (**2,365** base at **45.29%** churn; **$1,011,465.00** lost ARR) | Targets an independent **+5.26 pp** Logit churn penalty (**OR = 1.469**) responsible for **60.58%** of all churned MRR. |
| **P4** | **Run a Controlled Fiber Pricing & Service-Quality A/B Test:** Pair Fiber Optic ticket logs with a randomized promotional pricing experiment before rolling out broad rate discounts. | Pricing Strategy & Network CX | Month-to-month Fiber Optic (**2,128** accounts; **54.61%** churn; **72.22%** of lost MRR) | Resolves the **VIF = 9.19** collinearity ambiguity by separating network reliability defects from pure price elasticity before eroding ARPU. |
| **P5** | **Operationalize Calibrated Monthly Scoring in Power BI & DuckDB:** Refresh `Calibrated HGB` monthly (`Brier = 0.1359`, `ECE = 0.0135`) and publish Query 04's ranked CRM outreach list (`risk_decile` + `tier_priority_rank`) to the 3-page Power BI Executive Dashboard. | Data Science & BI Engineering | All **5,174** active retained subscribers | Sustains **72.99%** churn capture (**2.86x** top-decile lift) with auditable calibration accuracy. |
