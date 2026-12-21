# Telco Customer Churn, Cohort Retention & Revenue-at-Risk — Executive Report

## 1. Executive Summary & Headline KPIs

An end-to-end subscriber retention audit across **7,043** telecom accounts (**$456,116.60** monthly recurring revenue; **$5,473,399.20** annualized revenue run-rate) reveals a high-value revenue leakage problem: **revenue churn outpaces customer logo churn by +3.96 percentage points**. While **26.54%** of subscribers churned (**1,869** lost vs. **5,174** retained), they accounted for **30.50%** of portfolio MRR (**$139,130.85/month** or **$1,669,570.20/year** in lost ARR).

| Executive KPI | Verified Value | Business Context |
|---|---:|---|
| Total Subscribers | 7,043 | Zero duplicates; 11 tenure-zero accounts preserved |
| Logo Churn Rate / Retention Rate | 26.54% / 73.46% | 1,869 churned vs. 5,174 active retained accounts |
| Total Portfolio MRR / ARR | $456,116.60 / $5,473,399.20 | Reconciled across all grains (0.00 delta) |
| Churned MRR / Churned ARR | $139,130.85 / $1,669,570.20 | 30.50% MRR churn rate (+3.96 pp above logo churn) |
| Average Monthly Charge (Churned vs. Retained) | $74.44 vs. $61.27 | Churned accounts pay +$13.18/mo more (p < 0.0001) |
| Median Tenure (Churned vs. Retained) | 10.0 vs. 38.0 months | Churned subscribers average -19.59 months vs. retained |
| Active High-Risk Exposure (ML Scored) | 530 accounts ($488,397.00 ARR) | Probability-weighted expected loss: $310,884.07/yr |
| Base-Case Retention ROI (20% Save Rate) | $62,176.81 ARR saved | Range: $46,632.61 (15% save) to $77,721.02 (25% save) |

---

## 2. Key Findings & Statistical Root Causes

### Finding 1 — Severe Pareto Concentration in Month-to-Month Fiber Optic Subscribers
Revenue loss is not evenly distributed across the subscriber base. **Month-to-month contracts** (**3,875** customers; **55.02%** of accounts) churn at **42.71%** compared to **11.27%** on One-year contracts and **2.83%** on Two-year contracts (a **+39.88 pp** gap between Month-to-month and Two-year, confidence bounds **38.13** to **41.62 pp**, p < 0.0001), generating **86.86%** of all churned MRR (**$120,847.10/month** or **$1,450,165.20/year**).

Intersecting contract type with internet tier exposes a single dominant danger zone: **Month-to-month Fiber Optic** accounts (**2,128** customers, **30.21%** of the base) churn at **54.61%** and drive **72.22%** of total MRR loss (**$100,482.00/month**; **$1,205,784.00/year**).

![Logo vs MRR Churn and Segment Pareto](charts/01_logo_vs_mrr_churn_pareto.png)

### Finding 2 — Early-Lifecycle Onboarding Cliff & Contract Survival Divergence
Cohort survival analysis demonstrates that attrition is heavily front-loaded during initial onboarding:
- The `0-6m` cohort (**1,481** accounts) experiences **52.94%** logo churn and **61.55%** MRR churn, representing **35.86%** of all lost MRR (**$49,896.10/month**; **$598,753.20/year**).
- Churn falls monotonically as accounts mature: **35.89%** in `7-12m`, **28.71%** in `13-24m`, **20.39%** in `25-48m`, and **9.51%** in `49-72m`.
- Empirical Kaplan-Meier survival curves show Month-to-month retention dropping to **70.31%** by Month **12**, **58.59%** by Month **24**, and **49.11%** by Month **36**, whereas One-year contracts maintain **99.08%** survival at Month **12** (**95.93%** at Month **36**) and Two-year contracts maintain **100.0%** through Month **24** (**93.57%** at Month **72**).

![Tenure Cohort Retention and Kaplan-Meier Survival](charts/02_cohort_survival_kaplan_meier.png)

### Finding 3 — Confounding Control: Service Quality & Billing Friction Drive Churn, Not Price Alone
Naive univariate testing confirms churned accounts pay **+$13.18/month** more on average (confidence bounds **+$11.77** to **+$14.58**, Welch t = **18.408**, Mann-Whitney p < 0.0001; median **$79.65** vs. **$64.43**). However, **multivariate HC3 robust OLS** (**R-squared = 0.2737**, **n = 7,043**) paired with **Variance Inflation Factor (VIF)** diagnostics proves that raw price is heavily confounded by plan mix:
- Including cumulative lifetime billing introduces severe multicollinearity (**VIF = 9.51**), so it was excluded from both explanatory and predictive models.
- Even after excluding lifetime charges, monthly price retains **VIF = 9.19** and becomes **statistically insignificant** once service tier, contract length, payment method, and add-ons are controlled (**+0.067 pp** per dollar, confidence bounds **-0.020** to **+0.155 pp**, **p = 0.1326**).
- **True independent churn drivers (p < 0.001):** Fiber Optic service (**+11.79 pp** vs. DSL), Electronic Check payment (**+9.72 pp**), Paperless Billing (**+4.93 pp**), and Senior Citizen status (**+4.81 pp**).
- **True independent retention protectors (p < 0.001):** One-year contract (**-10.76 pp** vs. Month-to-month), Online Security (**-7.65 pp**), Tech Support (**-7.16 pp**), Two-year contract (**-6.10 pp**), and each additional month of tenure (**-0.452 pp**).

![HC3 Multivariate Controlled Drivers and Confounding Audit](charts/03_hc3_confounding_drivers.png)

### Finding 4 — Product Stickiness & Payment Friction Are Immediate Operational Levers
- **Security + Tech Support Stickiness:** Internet subscribers with **Neither** Online Security nor Tech Support (**2,553** accounts) churn at **48.96%**, generating **68.39%** of total lost MRR (**$95,152.55/month**). Adopting **Both** services (**1,099** accounts) slashes churn to **9.01%** — a **39.95 pp** reduction (confidence bounds **37.38** to **42.53 pp**, p < 0.0001).
- **Billing Friction:** **Electronic Check** payers (**2,365** accounts) churn at **45.29%** compared to **15.98%** across Autopay accounts (**16.71%** Bank Transfer Auto; **15.24%** Credit Card Auto) — a **+29.30 pp** gap (confidence bounds **26.91** to **31.69 pp**). Electronic Check alone drives **60.58%** of all churned MRR (**$84,288.75/month**; **$1,011,465.00/year**).

![Security Support Bundle and Payment Friction Risk](charts/04_security_support_and_payment_risk.png)

### Finding 5 — PR-Curve Threshold Tuning Unlocks Realistic Churn Recall & High-Lift Targeting
Three classifiers were benchmarked on an identical stratified holdout split (**5,634** training / **1,409** test accounts; **26.54%** positive rate), with probability thresholds tuned strictly via out-of-fold cross-validation Precision-Recall curves to avoid test leakage:

| Model | PR-AUC | ROC-AUC | Default 0.50 Recall | Default 0.50 F1 | PR-Tuned Threshold | Tuned Precision | Tuned Recall | Tuned F1 | Top-Decile Lift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting (Champion)** | **0.6560** | **0.8423** | 52.67% | 58.72% | **0.3452** | 55.96% | **70.32%** | **62.32%** | **2.94x** |
| RandomForest | 0.6348 | 0.8374 | 50.80% | 57.49% | 0.3467 | 54.94% | 71.39% | 62.09% | 2.73x |
| LogisticRegression Baseline | 0.6297 | 0.8391 | 54.55% | 58.79% | 0.3249 | 53.51% | 71.39% | 61.17% | 2.73x |

Moving the champion **HistGradientBoosting** classifier from the naive **0.50** threshold to the PR-tuned **0.3452** threshold raises churn Recall from **52.67%** to **70.32%** and lifts F1 from **58.72%** to **62.32%**. The top decile exhibits a **78.01%** realized churn rate (**2.94x** lift), and the top **20%** scored customers capture **50.53%** of all churn events. Holdout permutation importance confirms tenure (**0.16272** PR-AUC drop) and contract structure (**0.11264**) as the top non-linear signals, followed by Tech Support (**0.01751**), Internet Service (**0.01610**), and Online Security (**0.01510**).

![ML Precision-Recall Threshold Tuning and Permutation Importance](charts/05_ml_pr_curve_threshold_tuning.png)

### Finding 6 — Active Retained High-Risk Exposure & Quantified Retention ROI
Scoring all **5,174** currently active retained subscribers segments the active book into three actionable risk tiers:
- **High Risk (530 active accounts; 10.24% of active base; 63.42% avg churn probability):** Holds **$40,699.75/month** gross MRR (**$488,397.00/year** gross ARR) and **$25,907.01/month** (**$310,884.07/year**) in probability-weighted expected loss.
- **Medium Risk (1,053 active accounts; 20.35%; 34.22% avg probability):** Holds **$74,962.10/month** MRR (**$899,545.20/year** ARR).
- **Low Risk (3,591 active accounts; 69.40%; 6.55% avg probability):** Holds **$201,323.90/month** MRR (**$2,415,886.80/year** ARR).

Targeting the **530** active High-Risk accounts yields measurable annualized recovery across conservative to stretch save rates:
- **Conservative (15% save):** **$3,886.05/month** MRR (**$46,632.61/year** ARR)
- **Base Case (20% save):** **$5,181.40/month** MRR (**$62,176.81/year** ARR)
- **Stretch (25% save):** **$6,476.75/month** MRR (**$77,721.02/year** ARR)

![Active Retained Customer Revenue-at-Risk and Retention ROI](charts/06_active_revenue_at_risk_roi.png)

---

## 3. Data Limitations, Feature Timing & Analytical Caveats

1. **Cross-Sectional Snapshot & Right-Censoring:** The dataset is a cross-sectional snapshot covering **0** to **72** months of tenure without calendar signup dates. Eleven new accounts at tenure **0** had blank lifetime charges (imputed to **0.0** to preserve new-signup visibility) and **0.0%** observed churn due to incomplete first billing cycles. Matured-cohort verification confirms churn drops from **54.27%** among early accounts under **6** months (**1,371** accounts; **39.81%** of all churn) to **19.83%** among matured `6m+` accounts (**5,672**) and **17.49%** among matured `12m+` accounts (**4,974**).
2. **Feature Timing Classification:** The ML model is an **active-account snapshot risk scoring model** using observable tenure, contract, billing, and add-on states available prior to the next billing renewal. Post-event revenue loss fields were strictly excluded, and collinear lifetime charges were removed. Because tenure is included, this model is designed for ongoing CRM retention scoring of active subscribers rather than day-zero acquisition scoring.
3. **Observational Confounding vs. Randomized Causality:** While HC3 multivariate regression removes major observable confounders (proving raw monthly price is not the standalone driver), unmeasured factors such as local fiber outages or competitor promotions cannot be ruled out without controlled A/B retention experiments.
4. **PII Governance:** Automated value-level scanning confirmed zero raw emails, telephone numbers, or government IDs across all **7,043** records; boolean phone subscription flags were preserved unmasked.

---

## 4. Concrete, Data-Backed Business Recommendations

| Priority | Action | Accountable Owner | Target Segment | Expected Business Impact |
|---|---|---|---|---|
| **P1** | **Launch a 6-Month Onboarding & Contract Migration Playbook:** Offer Month-to-month Fiber Optic subscribers a structured One-year upgrade incentive (waived installation or bundled value-add) before Month 6, prioritizing the **530** ML High-Risk active accounts. | VP of Retention & Lifecycle CRM | Active High-Risk & `0-6m` Month-to-month Fiber accounts (**530** immediate CRM queue; **$488,397.00** gross ARR) | Captures **$46,632.61–$77,721.02** in annualized revenue recovery at **15%–25%** save rates (**$62,176.81** base case) while addressing the segment driving **72.22%** of lost MRR. |
| **P2** | **Bundle Online Security + Tech Support Into Fiber Tiers:** Shift Security and Tech Support from optional paid add-ons into default introductory bundles for Fiber Optic subscribers currently holding neither add-on. | Product Marketing & Pricing | Internet subscribers without Security/Support (**2,553** historical base at **48.96%** churn) | Controlled HC3 estimates associate Security (**-7.65 pp**) and Tech Support (**-7.16 pp**) with substantial independent churn reduction, narrowing the **39.95 pp** unbundled churn gap. |
| **P3** | **Execute an Electronic Check → Autopay Migration Campaign:** Trigger one-click autopay enrollment nudges and bill-credit incentives for Electronic Check accounts at billing confirmation. | Billing Operations & Digital Payments | Electronic Check accounts (**2,365** historical base at **45.29%** churn; **$1,011,465.00** lost ARR) | Addresses an independent **+9.72 pp** payment friction penalty and targets the channel behind **60.58%** of all churned MRR. |
| **P4** | **Audit Fiber Optic Network Reliability & Billing Transparency:** Pair customer support ticket logs with Fiber Optic churn cohorts to diagnose whether the **+11.79 pp** controlled Fiber penalty reflects service outages, speed gaps, or post-promotional bill shock. | Network Engineering & Customer Experience | Fiber Optic subscriber base (**3,096** accounts; **41.89%** churn; **$1,371,600.60** lost ARR) | Eliminates root-cause service dissatisfaction before retention discounts erode margin. |
| **P5** | **Operationalize Monthly PR-Tuned Risk Scoring in Power BI & CRM:** Refresh the **HistGradientBoosting** model monthly at the **0.3452** decision threshold and publish priority outreach queues directly into CRM and the 3-page Power BI Executive Dashboard. | Data Science & BI Analytics | All **5,174** active retained subscribers | Maintains **70.32%** churn capture (**2.94x** top-decile lift) and prevents budget waste on Low-Risk accounts (**69.40%** of active base at **6.55%** average risk). |
