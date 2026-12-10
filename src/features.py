"""Feature engineering. ONE module used by both training and serving -> no train/serve skew.

Two layers:
  1. CleanAndEngineer : stateless row-wise logic (cleaning, ratios, dates, flags).
  2. build_preprocessor: stateful, fit-on-train-only logic (impute, scale, encode)
     inside a ColumnTransformer, so it is cross-validated without leakage.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

SNAPSHOT = pd.Timestamp("2025-01-01")
TARGET = "churn"
ID_COL = "customer_id"
LEAKY = ["cancel_reason"]            # only known AFTER the customer churns -> must drop

RAW_INPUT_COLS = [
    "signup_date", "age", "gender", "city", "contract", "internet_service", "payment_method",
    "tenure_months", "monthly_charges", "total_charges", "num_support_calls", "late_payments",
    "data_usage_gb", "last_login_days", "tech_support", "referred",
]

NUMERIC = [
    "age", "tenure_months", "monthly_charges", "total_charges", "num_support_calls",
    "late_payments", "last_login_days", "log_data_usage", "calls_per_month",
    "late_per_month", "charge_gap", "signup_month", "charges_per_age_decade",
]
BINARY_FLAGS = ["referred", "age_missing", "usage_missing", "is_new_customer",
                "has_internet", "is_high_charge", "inactive_30d"]
ONEHOT = ["gender", "internet_service", "payment_method", "tech_support"]
ORDINAL = ["contract"]
HIGH_CARD = ["city"]


NUMERIC_RAW = ["age", "tenure_months", "monthly_charges", "total_charges", "num_support_calls",
               "late_payments", "data_usage_gb", "last_login_days", "referred"]


class CleanAndEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer: DataFrame in -> DataFrame out. Safe to apply to one row."""

    def __init__(self, charge_cap: float = 200.0):
        self.charge_cap = charge_cap

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = pd.DataFrame(X).copy()
        # enforce dtypes: a single JSON row with null becomes object dtype (train/serve skew!)
        for c in NUMERIC_RAW:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        # --- cleaning ---
        d["payment_method"] = d["payment_method"].astype("object").str.strip().str.title()
        d["tech_support"] = d["tech_support"].astype("object").fillna("Unknown")
        # outliers: cap rather than drop (a 10x charge is a data error, but keep the row)
        d["monthly_charges"] = d["monthly_charges"].clip(upper=self.charge_cap)
        # --- missing indicators (missingness itself can be signal, esp. MAR) ---
        d["age_missing"] = d["age"].isna().astype(int)
        d["usage_missing"] = d["data_usage_gb"].isna().astype(int)
        # --- dates ---
        signup = pd.to_datetime(d["signup_date"])
        d["signup_month"] = signup.dt.month
        # --- ratios / interactions ---
        t = d["tenure_months"].clip(lower=1)
        d["calls_per_month"] = d["num_support_calls"] / t
        d["late_per_month"] = d["late_payments"] / t
        d["charge_gap"] = d["total_charges"] / t - d["monthly_charges"]   # NaN if total missing
        d["charges_per_age_decade"] = d["monthly_charges"] / (d["age"] / 10)
        # --- transforms of skewed variable ---
        d["log_data_usage"] = np.log1p(d["data_usage_gb"])
        # --- business flags / bins ---
        d["is_new_customer"] = (d["tenure_months"] <= 6).astype(int)
        d["has_internet"] = (d["internet_service"] != "None").astype(int)
        d["is_high_charge"] = (d["monthly_charges"] > 90).astype(int)
        d["inactive_30d"] = (d["last_login_days"] > 30).astype(int)
        return d.drop(columns=["signup_date", "data_usage_gb"])


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    ordn = OrdinalEncoder(categories=[["Month-to-month", "One year", "Two year"]],
                          handle_unknown="use_encoded_value", unknown_value=-1)
    # TargetEncoder fits with internal cross-fitting -> no target leakage on train
    hc = TargetEncoder(target_type="binary", smooth="auto", cv=KFold(5, shuffle=True, random_state=0))
    return ColumnTransformer(
        [("num", num, NUMERIC), ("flags", "passthrough", BINARY_FLAGS), ("cat", cat, ONEHOT),
         ("ord", ordn, ORDINAL), ("hc", hc, HIGH_CARD)],
        verbose_feature_names_out=False).set_output(transform="pandas")


def make_pipeline(estimator) -> Pipeline:
    """Full pipeline = engineer -> preprocess -> model. This single object is what we deploy."""
    return Pipeline([("engineer", CleanAndEngineer()), ("prep", build_preprocessor()),
                     ("model", estimator)])
