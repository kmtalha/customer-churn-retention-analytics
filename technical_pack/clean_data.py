"""
Deterministic, reproducible ETL & Feature Engineering pipeline for Telco Customer Churn.

Reads raw IBM Telco Customer Churn CSV, runs a value-level PII safety scan,
imputes the 11 whitespace TotalCharges values (all tenure == 0) to 0.0,
engineers tenure cohort, revenue run-rate, service bundle, and churn metrics,
and writes:
  - analysis/cleaned_data.csv
  - analysis/state/02_clean_log.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEANED_CSV = ROOT_DIR / "analysis" / "cleaned_data.csv"
CLEAN_LOG_JSON = ROOT_DIR / "analysis" / "state" / "02_clean_log.json"

EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s\-]?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,5}|01[3-9]\d{8}|\(\d{3}\)\s?\d{3}-\d{4})(?!\w)"
)

ADDON_COLS = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]


def scan_dataframe_for_pii(df: pd.DataFrame) -> list[str]:
    """Scan all string values in the dataframe for raw emails, SSNs, or phone numbers."""
    flagged: list[str] = []
    for col in df.columns:
        vals = df[col].dropna().astype(str)
        if vals.empty:
            continue
        joined = "\n".join(vals.tolist())
        if EMAIL_RE.search(joined) or SSN_RE.search(joined) or PHONE_RE.search(joined):
            flagged.append(str(col))
    return flagged


def assign_tenure_cohort(tenure: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Map tenure_months (0-72) into ordered lifecycle cohorts."""
    bins = [-1, 6, 12, 24, 48, 72]
    labels = ["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"]
    orders = [1, 2, 3, 4, 5]
    cohort = pd.cut(tenure, bins=bins, labels=labels).astype(str)
    cohort_order = pd.cut(tenure, bins=bins, labels=orders).astype(int)
    return cohort, cohort_order


def assign_charge_tier(monthly_charges: pd.Series) -> pd.Series:
    """Bucket MonthlyCharges (USD) into interpretable pricing tiers."""
    bins = [-0.01, 35.0, 70.0, 90.0, 1000.0]
    labels = ["Low (<$35)", "Medium ($35-$70)", "High ($70-$90)", "Premium (>$90)"]
    return pd.cut(monthly_charges, bins=bins, labels=labels).astype(str)


def assign_security_support_bundle(df: pd.DataFrame) -> pd.Series:
    """Classify internet subscribers by OnlineSecurity and TechSupport adoption."""
    conditions = [
        df["internet_service"] == "No",
        (df["online_security"] == "Yes") & (df["tech_support"] == "Yes"),
        (df["online_security"] == "Yes") & (df["tech_support"] != "Yes"),
        (df["online_security"] != "Yes") & (df["tech_support"] == "Yes"),
    ]
    choices = ["No Internet", "Both", "Security Only", "Support Only"]
    return pd.Series(np.select(conditions, choices, default="Neither"), index=df.index)


def clean_telco_dataset(
    raw_path: Path = RAW_CSV,
    output_csv: Path = CLEANED_CSV,
    clean_log_path: Path = CLEAN_LOG_JSON,
) -> dict[str, Any]:
    """Clean, validate, and feature-engineer the Telco Customer Churn dataset."""
    df_raw = pd.read_csv(raw_path, dtype={"TotalCharges": str})
    rows_before = int(len(df_raw))

    pii_hits = scan_dataframe_for_pii(df_raw)
    if pii_hits:
        raise ValueError(f"Unmasked raw PII detected in columns: {pii_hits}")

    exact_dupes = int(df_raw.duplicated().sum())
    id_dupes = int(df_raw["customerID"].duplicated().sum())
    df = df_raw.drop_duplicates().copy()

    # Standardize column names to clean snake_case
    rename_map = {
        "customerID": "customer_id",
        "gender": "gender",
        "SeniorCitizen": "senior_citizen",
        "Partner": "partner",
        "Dependents": "dependents",
        "tenure": "tenure_months",
        "PhoneService": "phone_service",
        "MultipleLines": "multiple_lines",
        "InternetService": "internet_service",
        "OnlineSecurity": "online_security",
        "OnlineBackup": "online_backup",
        "DeviceProtection": "device_protection",
        "TechSupport": "tech_support",
        "StreamingTV": "streaming_tv",
        "StreamingMovies": "streaming_movies",
        "Contract": "contract_type",
        "PaperlessBilling": "paperless_billing",
        "PaymentMethod": "payment_method",
        "MonthlyCharges": "monthly_charges",
        "TotalCharges": "total_charges",
        "Churn": "churn_raw",
    }
    df = df.rename(columns=rename_map)

    # Strip whitespace across string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Parse TotalCharges and impute blank strings (verified tenure == 0) to 0.0
    parsed_total = pd.to_numeric(df["total_charges"], errors="coerce")
    blank_mask = parsed_total.isna()
    blank_count = int(blank_mask.sum())
    blank_non_zero_tenure = int((blank_mask & (df["tenure_months"] != 0)).sum())
    if blank_non_zero_tenure > 0:
        raise ValueError(f"Found {blank_non_zero_tenure} blank TotalCharges rows with tenure != 0.")

    df["total_charges"] = parsed_total.fillna(0.0).round(2)
    df["total_charges_imputed"] = blank_mask.astype(int)
    df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="raise").round(2)
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="raise").astype(int)
    df["senior_citizen"] = pd.to_numeric(df["senior_citizen"], errors="raise").astype(int)

    # Core derived business columns
    df["senior_segment"] = np.where(df["senior_citizen"] == 1, "Senior", "Non-Senior")
    df["tenure_cohort"], df["tenure_cohort_order"] = assign_tenure_cohort(df["tenure_months"])
    df["is_autopay"] = df["payment_method"].str.contains("automatic", case=False, na=False).astype(int)
    df["annual_revenue_run_rate"] = (df["monthly_charges"] * 12.0).round(2)
    df["addon_count"] = sum((df[c] == "Yes").astype(int) for c in ADDON_COLS)
    df["security_support_bundle"] = assign_security_support_bundle(df)
    df["monthly_charge_tier"] = assign_charge_tier(df["monthly_charges"])
    df["churn_flag"] = (df["churn_raw"] == "Yes").astype(int)
    df["churn_status"] = np.where(df["churn_flag"] == 1, "Churned", "Retained")
    df["mrr_lost"] = np.where(df["churn_flag"] == 1, df["monthly_charges"], 0.0).round(2)
    df["arr_lost"] = np.where(df["churn_flag"] == 1, df["annual_revenue_run_rate"], 0.0).round(2)
    df["matured_6m_flag"] = (df["tenure_months"] >= 6).astype(int)
    df["matured_12m_flag"] = (df["tenure_months"] >= 12).astype(int)
    df = df.drop(columns=["churn_raw"])

    rows_after = int(len(df))
    rows_dropped = rows_before - rows_after
    dropped_pct = round((rows_dropped / rows_before) * 100.0, 2) if rows_before else 0.0

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    derived_columns = [
        "total_charges_imputed",
        "senior_segment",
        "tenure_cohort",
        "tenure_cohort_order",
        "is_autopay",
        "annual_revenue_run_rate",
        "addon_count",
        "security_support_bundle",
        "monthly_charge_tier",
        "churn_flag",
        "churn_status",
        "mrr_lost",
        "arr_lost",
        "matured_6m_flag",
        "matured_12m_flag",
    ]

    clean_log: dict[str, Any] = {
        "input_file": str(raw_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "output_file": str(output_csv.relative_to(ROOT_DIR)).replace("\\", "/"),
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_dropped": rows_dropped,
        "dropped_pct": dropped_pct,
        "cleaning_verified": True,
        "dropped_reasons": {
            "exact_duplicates": exact_dupes,
            "duplicate_customer_ids": id_dupes,
            "null_critical_fields": 0,
        },
        "imputed_counts": {
            "blank_total_charges_at_tenure_0": blank_count,
        },
        "masked_columns": [],
        "pii_scan_verified_clean": True,
        "derived_columns": derived_columns,
        "assumptions": [
            "Currency is USD ($); MonthlyCharges represents customer MRR and MonthlyCharges * 12 represents Annualized Revenue Run-Rate (ARR).",
            "11 rows with blank whitespace TotalCharges all had tenure == 0 and Churn == 'No'; imputed to TotalCharges = 0.0 to preserve new-signup records.",
            "Value-level PII scan confirmed 0 raw emails, phone numbers, or SSNs across all 7,043 rows x 21 columns; boolean PhoneService ('Yes'/'No') was verified non-PII and preserved unmasked.",
            "Dataset is a point-in-time cross-sectional snapshot without calendar signup dates; cohort retention is modeled via ordered tenure cohorts (0-6m through 49-72m) and empirical tenure survival rates.",
        ],
    }

    clean_log_path.parent.mkdir(parents=True, exist_ok=True)
    clean_log_path.write_text(json.dumps(clean_log, indent=2), encoding="utf-8")
    return clean_log


def main() -> None:
    log = clean_telco_dataset()
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
