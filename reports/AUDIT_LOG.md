# Data Quality & QA Verification Log

**QA Status:** `PASS`
**Automated Verification:** `pytest -v` (`7/7 PASSED`, fresh-clone safe), zero-delta relational reconciliation (`0.00` delta), value-level PII scan (`0` leaks), Power BI curated DAX & portability check (`0` hardcoded paths), and full report/README artifact verification (`PASS`).

---

## 1. Analytical Assumptions & Methodology

- **Revenue Definitions (USD):** `MonthlyCharges` = Monthly Recurring Revenue (MRR); `MonthlyCharges × 12` = Annualized Revenue Run-Rate (ARR).
- **Edge-Case Handling (`TotalCharges` whitespace):** Exactly **11** records had blank `" "` strings in `TotalCharges`; 100% had `tenure == 0` and `Churn == 'No'`. All 11 were imputed to `0.0` (`total_charges_imputed = 1`) to preserve newly acquired subscribers.
- **Relational Star-Schema Normalization:** Flat subscriber records are normalized into `data/warehouse/dim_customers.csv`, `dim_subscriptions.csv`, `fact_billing.csv`, and `fact_ml_risk_scores.csv` (all `7,043` unique `customer_id` rows) so all analytical SQL scripts execute real multi-table `INNER JOIN`s.
- **Explanatory Modeling (Logit vs. LPM):** HC3 LPM produced `1,075` negative out-of-bounds predictions (`15.26%`), compressing the Two-year contract estimate (`-6.10 pp` vs. `-18.33 pp` Logit AME). Multivariate Logistic Regression (`Pseudo-R² = 0.2750`) is therefore the primary explanatory model, and `MonthlyCharges` (`VIF = 9.19`) is documented as structurally collinear with Fiber Optic pricing requiring a controlled pricing A/B test.
- **Calibrated ML & Explicit 2-Tier Policy:** 5-fold sigmoid calibration (`CalibratedClassifierCV`) reduced HGB calibration error (ECE) by 45% (`0.0244 → 0.0135`, `Brier = 0.1359`). Active subscribers are routed via an explicit 2-tier policy aligned directly to the CV PR-tuned threshold (`0.3397`): Tier 1 Call (`p >= 0.50`, `488` accounts) and Tier 2 Automated Email (`0.3397 <= p < 0.50`, `538` accounts), with Net ROI explicitly deducting outreach, TP save incentives, and 30% FP offer leakage (`$6,216.30`).

---

## 2. Row Counts & Reconciliation

| Verification Check | Verified Value |
|---|---:|
| Raw Input Rows (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`) | `7,043` |
| Normalized Warehouse Tables (`dim_customers`, `dim_subscriptions`, `fact_billing`, `fact_ml_risk_scores`) | `7,043` each |
| Dropped Rows / Duplicates | `0` / `0` |
| Imputed `TotalCharges` (`tenure == 0`) | `11` |
| Multi-Table SQL vs. Python MRR / ARR Delta | `0.00` |
| Raw PII Leaks (Emails / Phones / SSNs) | `0` |
