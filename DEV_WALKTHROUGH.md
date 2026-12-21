# ডেভেলপার ওয়াকথ্রু ও ইন্টারভিউ গাইড (বাংলায়) — Telco Customer Churn, Cohort Retention & Revenue-at-Risk

এই ডকুমেন্টে পুরো প্রজেক্টের **আর্কিটেকচার, ডেটা ক্লিনিং সিদ্ধান্ত, SQL লজিক, স্ট্যাটিস্টিক্যাল কনফাউন্ডিং অডিট, ML PR-Curve Threshold Tuning, ৩-পেজ SaaS Power BI (`.pbip`) মডেলিং**, এবং **ডাটা অ্যানালিস্ট / ডাটা সায়েন্টিস্ট ইন্টারভিউয়ের সবচেয়ে গুরুত্বপূর্ণ প্রশ্নোত্তর** সহজ বাংলায় সাজানো হয়েছে।

---

## ১. প্রজেক্টের মূল ব্যবসায়িক গল্প (The Business Story)

ইন্টারভিউয়ে প্রজেক্টটি **৩০ সেকেন্ডে পিচ** করার সবচেয়ে শক্তিশালী উপায় হলো *"Revenue Churn vs. Logo Churn"* দিয়ে শুরু করা:

> "৭,০৪৩ জন টেলিকম কাস্টমারের ($5.47M ARR) ওপর এন্ড-টু-এন্ড রিটেনশন অ্যানালিটিক্স করে দেখেছি যে **Logo Churn ২৬.৫৪% হলেও MRR Churn ৩০.৫০% (+৩.৯৬ pp বেশি)** — অর্থাৎ আমাদের হাই-ভ্যালু কাস্টমাররা তুলনামূলক বেশি হারে ছেড়ে যাচ্ছে ($74.44 vs. $61.27 ARPU), যার ফলে বছরে **$1.67M ARR** লিক হচ্ছে। এর **৭২.২২%** শুধু একটি সেগমেন্ট (*Month-to-month Fiber Optic*) থেকে আসছে। **HC3 Multivariate OLS ও VIF** দিয়ে প্রমাণ করেছি যে শুধু বেশি দাম (`MonthlyCharges`, VIF=9.19, p=0.133) মূল কারণ নয় — বরং **Fiber Optic সার্ভিস (+11.79 pp)** ও **Electronic Check পেমেন্ট (+9.72 pp)** আসল স্বাধীন ড্রাইভার। এরপর **HistGradientBoosting** মডেলে **CV PR-Curve Threshold Tuning (0.3452)** করে Churn Recall **৫২.৬৭% থেকে ৭০.৩২%**-এ উন্নীত করেছি, যা ৫৩০ জন হাই-রিস্ক অ্যাক্টিভ কাস্টমারকে চিহ্নিত করে বছরে **$46.6K–$77.7K ARR** বাঁচানোর রোডম্যাপ দিয়েছে।"

---

## ২. এন্ড-টু-এন্ড আর্কিটেকচার ও ফোল্ডার কাঠামো

| ধাপ | ফাইল | কাজ ও টেকনিক্যাল সিদ্ধান্ত |
|---|---|---|
| **১. ETL & PII Audit** | `technical_pack/clean_data.py` | কাঁচা CSV থেকে `7,043` রো ক্লিন করে `analysis/cleaned_data.csv` ও `02_clean_log.json` বানায়। `TotalCharges`-এর ১১টি খালি স্পেস (`" "`) রো-এর সবগুলোই `tenure == 0` এবং `Churn == No` হওয়ায় ড্রপ না করে `0.0` impute করা হয়েছে (`total_charges_imputed = 1`)। ভ্যালু-লেভেল PII স্ক্যানে ০টি ইমেইল/ফোন/SSN পাওয়া গেছে (`PhoneService` বুলিয়ান কলাম হওয়ায় মাস্ক করা হয়নি)। |
| **২. EDA, Stats & ML** | `technical_pack/eda_analysis.py` | শূন্য-ডেল্টা অ্যাকাউন্টিং রিকনসিলিয়েশন, Welch t-test + Mann-Whitney U + 95% CI, HC3 Robust OLS + VIF, Kaplan-Meier Survival, এবং ৩টি ML মডেলের (`LogisticRegression`, `HistGradientBoosting`, `RandomForest`) 5-Fold CV OOF PR-Curve Threshold Tuning + Holdout Permutation Importance। |
| **৩. Read-Only SQL** | `queries/01–04_*.sql` | DuckDB/ANSI Read-Only SQL — CTE, `NULLIF` সেফ ডিভিশন, `SUM() OVER`, `LAG()`, `RANK()`, `NTILE(10)`, `DENSE_RANK()` দিয়ে এক্সিকিউটিভ KPI, কোহর্ট সারভাইভাল, প্যারেটো র‍্যাংকিং ও CRM প্রায়োরিটি কিউ। |
| **৪. ভিজুয়ালাইজেশন ও Excel** | `technical_pack/generate_charts.py`, `build_excel_workbook.py` | FinTech প্যালেটে ৬টি 300 DPI এডিটোরিয়াল চার্ট (`analysis/charts/`) এবং লাইভ `SUMIF`/`COUNTIFS` ফর্মুলাসহ ৪-ট্যাব ফরম্যাটেড Excel ওয়ার্কবুক। |
| **৫. Power BI (`.pbip`)** | `analysis/powerbi/TelcoRetain_Churn_Analytics.pbip` | ৩-পেজ SaaS ড্যাশবোর্ড (`Executive Overview`, `Cohort & Drivers`, `ML Revenue at Risk`), 2x Retina PNG ওয়ালপেপার, ক্লিকেবল সাইডবার ন্যাভিগেশন, এবং পোর্টেবল `DataFolderPath` প্যারামিটার (কোনো হার্ডকোডেড `F:\` বা `C:\Users\` পাথ নেই)। |
| **৬. Notebook, Tests & CI** | `notebooks/`, `tests/test_pipeline.py`, `.github/workflows/ci.yml` | সম্পূর্ণ এক্সিকিউটেড Jupyter Notebook, ৬টি `pytest` অ্যাসারশন, এবং GitHub Actions CI পাইপলাইন। |

---

## ৩. মূল টেকনিক্যাল সিদ্ধান্তগুলো কেন নেওয়া হয়েছে?

### ক) `TotalCharges`-এর ১১টি খালি রো ড্রপ না করে `0.0` Impute কেন করা হলো?
অনেক বিগিনার টিউটোরিয়ালে `df.dropna()` করে ওই ১১টি রো ফেলে দেওয়া হয়। কিন্তু আমরা প্রোফাইলিং করে দেখেছি যে ওই ১১টি কাস্টমারের **সবারই `tenure = 0`** এবং **সবাই `Churn = No`** — অর্থাৎ তারা একদম নতুন সাইনআপ যাদের প্রথম বিল এখনো জেনারেট হয়নি। এদের ড্রপ করলে নতুন কাস্টমার অ্যাকুইজিশনের ডেটা হারিয়ে যেত; তাই `0.0` impute করে `total_charges_imputed` ফ্ল্যাগ যোগ করে সম্পূর্ণ ট্রেসাবিলিটি রাখা হয়েছে।

### খ) কেন `MonthlyCharges` বেশি হলেই "দাম বেশি বলে চার্ন হচ্ছে" বলা যাবে না? (Confounding & VIF)
Univariate অ্যানালাইসিসে দেখা যায় চার্ন করা কাস্টমারদের গড় বিল **$74.44** বনাম রিটেইনডদের **$61.27** (`+$13.18/mo`, `p < 0.0001`)। কিন্তু **HC3 Robust Multivariate OLS** চালিয়ে দেখা গেল:
1. `total_charges` যোগ করলে **VIF = 9.51** হয় (কারণ `TotalCharges ≈ tenure × MonthlyCharges`), তাই একে বাদ দেওয়া হয়েছে।
2. বাকি ফিচার কন্ট্রোল করার পর `MonthlyCharges`-এর **VIF = 9.19** এবং এর কন্ট্রোলড ইফেক্ট মাত্র **+0.067 pp/$ (`p = 0.1326`, স্ট্যাটিস্টিক্যালি ইনসিগনিফিক্যান্ট)**!
3. এর মানে হলো — শুধু বেশি দামের জন্য নয়, বরং **Fiber Optic (+11.79 pp)** (সম্ভবত নেটওয়ার্ক/প্রোমো-বিল শক) এবং **Electronic Check (+9.72 pp)** পেমেন্ট ফ্রিকশনের জন্যই হাই-ARPU কাস্টমাররা বেশি চার্ন করছে।

### গ) কেন ডিফল্ট `0.50` থ্রেশহোল্ড বাদ দিয়ে PR-Curve Threshold Tuning করা হলো?
চার্ন ডেটা ইমব্যালেন্সড (`26.54%` পজিটিভ রেট)। চ্যাম্পিয়ন **HistGradientBoosting** মডেলে ডিফল্ট `0.50` থ্রেশহোল্ডে **Recall ছিল মাত্র ৫২.৬৭%** — অর্থাৎ প্রায় অর্ধেক সম্ভাব্য চার্নারকে মডেল ধরতেই পারছিল না!
- টেস্ট সেট লিকেজ এড়াতে আমরা **ট্রেইনিং ডেটার ওপর 5-Fold Cross-Validation Out-of-Fold (OOF) প্রবাবিলিটি** ব্যবহার করে Precision-Recall কার্ভে সর্বোচ্চ F1 পয়েন্ট (**`threshold = 0.3452`**) বের করেছি।
- এরপর সেই থ্রেশহোল্ড আনটাচড ২০% হোল্ডআউট টেস্ট সেটে (`n = 1,409`) অ্যাপ্লাই করে **Recall ৫২.৬৭% → ৭০.৩২% (+১৭.৬৫ pp)** এবং **F1 ৫৮.৭২% → ৬২.৩২%** পেয়েছি, সাথে **Top-Decile Lift = 2.94x**!

---

## ৪. ইন্টারভিউ Q&A (Data Analyst / Data Scientist / BI Developer)

### প্রশ্ন ১: Logo Churn আর MRR Churn-এর পার্থক্য কী, এবং এই ডেটাসেটে কেন MRR Churn বেশি?
**উত্তর:** Logo Churn শুধু কাস্টমার সংখ্যা গোনে (`1,869 / 7,043 = 26.54%`), যেখানে `$20/mo` এবং `$110/mo` কাস্টমারের ওয়েট সমান। MRR Churn রেভিনিউ-ওয়েটেড (`$139,130.85 / $456,116.60 = 30.50%`)। যেহেতু আমাদের হাই-ARPU Fiber Optic কাস্টমাররা (`$87–$91/mo`) বেশি চার্ন করছে, তাই MRR Churn Logo Churn-এর চেয়ে **+3.96 pp** বেশি — ফাইন্যান্স ও সি-সুইটের কাছে এটাই সবচেয়ে বড় রেড ফ্ল্যাগ।

### প্রশ্ন ২: ডেটাসেটে তো কোনো `signup_date` বা `churn_date` কলাম নেই — তাহলে Cohort Retention ও Survival Analysis কীভাবে করলে?
**উত্তর:** এটি একটি cross-sectional snapshot ডেটাসেট (`tenure` `0` থেকে `72` মাস)। তাই আমি অর্ডার্ড **Tenure Cohorts (`0-6m`, `7-12m`, `13-24m`, `25-48m`, `49-72m`)** এবং `tenure`-এর ওপর **Empirical Kaplan-Meier Survival Estimator** (`∏ (1 - d_t / n_t)`) ব্যবহার করেছি। পাশাপাশি **Right-Censoring Check** করে রিপোর্ট করেছি যে `tenure = 0`-এর ১১ জন কাস্টমার এখনো প্রথম বিলিং সাইকেল শেষ করেনি (`0.0%` churn), আর `<6m` আর্লি কোহর্টে চার্ন **54.27%** হলেও ম্যাচিউরড `6m+` কোহর্টে **19.83%** এবং `12m+` কোহর্টে **17.49%**।

### প্রশ্ন ৩: তোমার SQL কুয়েরিতে Window Functions কোথায় এবং কেন ব্যবহার করেছ?
**উত্তর:**
- `02_tenure_cohort_retention_survival.sql`-এ `SUM(churned_mrr_usd) OVER (ORDER BY tenure_cohort_order ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)` দিয়ে **Cumulative MRR Loss Curve** এবং `LAG()` দিয়ে আগের কোহর্টের তুলনায় **Retention Lift (pp)** বের করেছি।
- `03_segment_pareto_and_window_ranking.sql`-এ `RANK() OVER (ORDER BY churned_mrr_usd DESC)` এবং Cumulative Pareto Share দিয়ে দেখিয়েছি যে শীর্ষ ১টি সেগমেন্টই (`Month-to-month | Fiber optic`) **72.22%** লস্ট MRR তৈরি করছে।
- `04_active_customer_risk_prioritization.sql`-এ `NTILE(10)` ও `DENSE_RANK() OVER (PARTITION BY risk_tier ORDER BY expected_arr_loss_usd DESC)` দিয়ে CRM টিমের জন্য অ্যাক্টিভ কাস্টমারদের প্রায়োরিটি লিস্ট বানিয়েছি।

### প্রশ্ন ৪: ইমব্যালেন্সড চার্ন মডেলে ROC-AUC-এর বদলে PR-AUC এবং Threshold Tuning কেন বেশি গুরুত্বপূর্ণ?
**উত্তর:** পজিটিভ ক্লাস কম (`26.54%`) হলে True Negatives অনেক বেশি থাকে, ফলে ROC-AUC অনেক সময় অতিরিক্ত অপটিমিস্টিক দেখায়। **PR-AUC (`0.6560` vs. no-skill baseline `0.2654`)** সরাসরি পজিটিভ ক্লাসের Precision-Recall ট্রেডঅফ মাপে। আর রিটেনশন ক্যাম্পেইনে একজন চার্নার মিস করার (False Negative) ক্ষতি একটি ডিসকাউন্ট/কল দেওয়ার (False Positive) খরচের চেয়ে অনেক বেশি — তাই `0.50`-এর বদলে OOF PR-Curve টিউনিং (`0.3452`) করে Recall **70.32%**-এ নেওয়া হয়েছে।

### প্রশ্ন ৫: টেস্ট সেট লিকেজ (Data Leakage) কীভাবে ঠেকালে?
**উত্তর:** ৩ ভাবে:
1. **Post-event ফিচার বাদ দিয়েছি:** `mrr_lost`, `arr_lost`, `churn_status` কখনোই ফিচার হিসেবে দিইনি; `total_charges` (VIF=9.51) বাদ দিয়েছি।
2. **Pipeline-এর ভেতরে Preprocessing:** `StandardScaler` ও `OneHotEncoder` সবই `sklearn.pipeline.Pipeline`-এর ভেতরে রাখা হয়েছে যেন `fit()` শুধু ট্রেন ফোল্ডে হয়।
3. **Out-of-Fold Threshold Tuning:** থ্রেশহোল্ড (`0.3452`) কখনোই টেস্ট সেট দেখে বাছা হয়নি — কেবল ট্রেন সেটের 5-Fold CV OOF প্রেডিকশন থেকে বের করে টেস্ট সেটে ইভ্যালুয়েট করা হয়েছে।

### প্রশ্ন ৬: Power BI-তে `.pbix`-এর বদলে `.pbip` এবং `DataFolderPath` প্যারামিটার কেন ব্যবহার করেছ?
**উত্তর:** `.pbix` একটি প্রোপ্রাইটারি বাইনারি ফাইল, যা Git-এ diff বা কোড-রিভিউ করা যায় না। Microsoft-এর অফিশিয়াল **Power BI Project (`.pbip` + TMDL + PBIR-Legacy)** টেক্সট-বেসড হওয়ায় সম্পূর্ণ Git-friendly এবং কোনো প্রিভিউ ফ্ল্যাগ ছাড়াই Power BI Desktop-এ ওপেন হয়। আর `expressions.tmdl`-এ পোর্টেবল `DataFolderPath` প্যারামিটার ব্যবহার করায় কোনো পার্সোনাল ড্রাইভ পাথ (`F:\...`) লিক হয় না এবং অন্য যেকোনো মেশিনে ১ ক্লিকে ডেটা রিফ্রেশ করা যায়।

### প্রশ্ন ৭: বিজনেসকে মাত্র ১টি অ্যাকশন নিতে বললে কোনটা বলবে?
**উত্তর:** প্রথমেই ৫৩০ জন **Active High-Risk** কাস্টমার (বিশেষত প্রথম ৬ মাসের **Month-to-month Fiber Optic** ও **Electronic Check** গ্রাহক) টার্গেট করে **One-year কন্ট্রাক্ট + Online Security/Tech Support বান্ডেল + Autopay ইনসেন্টিভ** ক্যাম্পেইন চালাতে বলব। মাত্র **২০% সেভ রেটেই বছরে $62,176.81 ARR** বাঁচবে, এবং যেহেতু মডেল Top-Decile-এ **2.94x lift** দেয়, তাই মার্কেটিং বাজেট নষ্ট না করে সরাসরি সর্বোচ্চ-ROI অ্যাকাউন্টগুলোতে ফোকাস করা যাবে।
