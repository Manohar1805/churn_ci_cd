"""Generate a synthetic telecom-churn dataset with realistic problems baked in.

Traps planted on purpose (great interview talking points):
  * missing values (MCAR + MAR: heavy users skip usage logging)
  * outliers in monthly_charges / data_usage
  * duplicate rows
  * high-cardinality categorical (city)
  * a LEAKAGE column (cancel_reason exists only after churn)
  * class imbalance (~20-25% churn)
  * inconsistent casing in a categorical
"""
from pathlib import Path
import numpy as np
import pandas as pd

SNAPSHOT = pd.Timestamp("2025-01-01")
rng = np.random.default_rng(42)


def make(n: int = 20000) -> pd.DataFrame:
    tenure = np.clip(rng.gamma(2.2, 14, n).astype(int), 1, 72)
    signup_date = SNAPSHOT - pd.to_timedelta(tenure * 30 + rng.integers(0, 30, n), unit="D")
    age = np.clip(rng.normal(41, 13, n), 18, 85).round()
    gender = rng.choice(["Male", "Female"], n)
    cities = [f"city_{i:02d}" for i in range(50)]
    city = rng.choice(cities, n, p=np.random.default_rng(1).dirichlet(np.ones(50) * 2))
    city_risk = dict(zip(cities, np.random.default_rng(2).normal(0, 0.35, 50)))
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["Fiber", "DSL", "None"], n, p=[0.45, 0.40, 0.15])
    payment = rng.choice(["Credit card", "Bank transfer", "Electronic check", "Mailed check"], n,
                         p=[0.28, 0.27, 0.30, 0.15])
    base = {"Fiber": 80, "DSL": 55, "None": 25}
    monthly = np.array([base[i] for i in internet]) + rng.normal(0, 8, n)
    monthly = np.clip(monthly, 15, None)
    support_calls = rng.poisson(np.where(internet == "Fiber", 2.0, 1.1))
    late_payments = rng.poisson(0.6 + (payment == "Electronic check") * 0.8)
    data_usage = np.where(internet == "None", 0, rng.lognormal(3.0, 0.8, n))
    last_login_days = rng.exponential(12, n).round()
    tech_support = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])
    referred = rng.choice([0, 1], n, p=[0.8, 0.2])
    total = monthly * tenure * rng.normal(1.0, 0.03, n)

    # --- true churn mechanism (logistic) ---
    z = (-2.5
         + 1.3 * (contract == "Month-to-month") - 1.2 * (contract == "Two year")
         + 0.6 * (internet == "Fiber")
         - 0.035 * tenure
         + 0.012 * (monthly - 60)
         + 0.28 * support_calls
         + 0.22 * late_payments
         + 0.015 * last_login_days
         - 0.5 * (tech_support == "Yes")
         - 0.4 * referred
         + 0.4 * (payment == "Electronic check")
         + np.array([city_risk[c] for c in city])
         + rng.normal(0, 0.5, n))
    churn = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    df = pd.DataFrame(dict(
        customer_id=[f"C{100000 + i}" for i in range(n)], signup_date=signup_date, age=age,
        gender=gender, city=city, contract=contract, internet_service=internet,
        payment_method=payment, tenure_months=tenure, monthly_charges=monthly.round(2),
        total_charges=total.round(2), num_support_calls=support_calls,
        late_payments=late_payments, data_usage_gb=data_usage.round(2),
        last_login_days=last_login_days, tech_support=tech_support, referred=referred,
        churn=churn))

    # leakage trap
    reasons = rng.choice(["price", "service", "competitor", "relocation"], n)
    df["cancel_reason"] = np.where(df.churn == 1, reasons, None)

    # ---- messiness ----
    df.loc[rng.random(n) < 0.05, "age"] = np.nan                                  # MCAR
    heavy = df.data_usage_gb > df.data_usage_gb.quantile(0.8)
    df.loc[heavy & (rng.random(n) < 0.25), "data_usage_gb"] = np.nan              # MAR
    df.loc[rng.random(n) < 0.02, "total_charges"] = np.nan
    df.loc[rng.random(n) < 0.004, "monthly_charges"] *= 10                        # outliers
    df.loc[rng.random(n) < 0.03, "payment_method"] = df.payment_method.str.upper()  # dirty casing
    df.loc[rng.random(n) < 0.02, "tech_support"] = np.nan
    df = pd.concat([df, df.sample(60, random_state=1)], ignore_index=True)        # duplicates
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "churn_raw.csv"
    df = make()
    df.to_csv(out, index=False)
    print(f"wrote {out}  shape={df.shape}  churn_rate={df.churn.mean():.3f}")
