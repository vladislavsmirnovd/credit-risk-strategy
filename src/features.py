"""Feature lists derived from config. Single source of truth for what models may see."""
from __future__ import annotations

from src.common import CFG

ALLOWED: list[str] = list(CFG["features"]["allowed"])
PRICING: list[str] = list(CFG["features"]["pricing"])
LEAKAGE: list[str] = list(CFG["features"]["leakage"])
LEAKAGE_PREFIXES: list[str] = list(CFG["features"]["leakage_prefixes"])

# Main scorecard and LightGBM challenger: application data only, no LC pricing.
MODEL_FEATURES: list[str] = [f for f in ALLOWED if f not in PRICING]

# emp_length is converted to numeric years in sql/04_model_input.sql.
CATEGORICAL: list[str] = ["home_ownership", "verification_status", "purpose", "addr_state"]

# Expected direction of bad rate as the feature grows: where it makes business sense the
# binning is forced monotonic; elsewhere optbinning picks the trend ("auto_asc_desc").
MONOTONIC_TREND: dict[str, str] = {
    "fico_range_low": "descending",
    "fico_range_high": "descending",
    "annual_inc": "descending",
    "credit_hist_months": "descending",
    "mort_acc": "descending",
    "emp_length": "descending",
    "dti": "ascending",
    "revol_util": "ascending",
    "inq_last_6mths": "ascending",
    "delinq_2yrs": "ascending",
    "loan_amnt": "ascending",
}
NUMERIC: list[str] = [f for f in MODEL_FEATURES if f not in CATEGORICAL]

# Outcome columns in loans.parquet: never features.
OUTCOME_COLUMNS: list[str] = [
    "bad", "loan_status", "total_pymnt", "total_rec_prncp", "recoveries",
    "collection_recovery_fee", "last_pymnt_d", "mob_at_default", "no_payment_flag",
    "ead", "lgd", "realised_profit",
]


def is_leakage(col: str) -> bool:
    return (
        col in LEAKAGE
        or col in OUTCOME_COLUMNS
        or any(col.startswith(p) for p in LEAKAGE_PREFIXES)
    )
