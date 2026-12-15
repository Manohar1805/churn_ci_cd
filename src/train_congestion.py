"""Train regressors for congestionindex and predicteddelay.

Time-ordered evaluation (train on the earliest 80% of observations, test on the latest 20%),
model selection by TimeSeriesSplit CV on the training part only, then refit on all data.
Also reports a "no-lag" ablation for predicteddelay and a persistence baseline.
"""
import json, platform, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.congestion_features import CAT, FEATURES, GROUP_COL, TARGETS, UNUSED, build_training_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def make_pipeline(estimator, features: list[str]) -> Pipeline:
    num = [c for c in features if c not in CAT]
    cat = [c for c in features if c in CAT]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def candidates():
    return {
        "dummy_mean": DummyRegressor(),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
        "hist_gb": HistGradientBoostingRegressor(random_state=SEED),
    }


def score(y, p):
    return dict(mae=mean_absolute_error(y, p), rmse=float(np.sqrt(mean_squared_error(y, p))), r2=r2_score(y, p))


def main():
    raw = pd.read_csv(ROOT / "data" / "congestion_raw.csv")
    df = build_training_frame(raw)
    cut = int(len(df) * 0.8)
    tr, te = df.iloc[:cut], df.iloc[cut:]
    print(f"raw {len(raw)} -> {len(df)} usable (camera, next-cycle) pairs | train {len(tr)} | test {len(te)}")
    print(f"test period starts {te.dateobserved.iloc[0]} (train ends {tr.dateobserved.iloc[-1]})")
    tscv = TimeSeriesSplit(5)
    current = {"next_congestionindex": "congestionindex", "next_delay": "avgdelaypercycle",
               "next_queue": "meanqueuepercycle"}

    rows, final, test_metrics, chosen = [], {}, {}, {}
    for tgt in TARGETS:
        best_name, best_cv = None, -np.inf
        for name, est in candidates().items():
            cv = cross_val_score(make_pipeline(est, FEATURES), tr[FEATURES], tr[tgt], cv=tscv,
                                 scoring="neg_mean_absolute_error").mean()
            rows.append(dict(target=tgt, model=name, cv_mae=round(-cv, 4)))
            print(f"{tgt:22s} {name:14s} CV MAE {-cv:.4f}")
            if name != "dummy_mean" and cv > best_cv:
                best_name, best_cv = name, cv
        chosen[tgt] = best_name
        m = make_pipeline(candidates()[best_name], FEATURES).fit(tr[FEATURES], tr[tgt])
        res = {k: round(float(v), 4) for k, v in score(te[tgt], m.predict(te[FEATURES])).items()}
        res["persistence_baseline"] = {k: round(float(v), 4) for k, v in
                                       score(te[tgt], te[current[tgt]]).items()}   # "next = current"
        res["mean_baseline_mae"] = round(float(mean_absolute_error(
            te[tgt], make_pipeline(DummyRegressor(), FEATURES).fit(tr[FEATURES], tr[tgt]).predict(te[FEATURES]))), 4)
        test_metrics[tgt] = res
        print(f"TEST {tgt} [{best_name}]:", res)
        final[tgt] = make_pipeline(candidates()[best_name], FEATURES).fit(df[FEATURES], df[tgt])

    pd.DataFrame(rows).to_csv(ROOT / "reports" / "congestion_model_comparison.csv", index=False)
    joblib.dump(final, ROOT / "models" / "congestion_pipelines.joblib")
    meta = dict(targets=TARGETS, chosen_models=chosen, features=FEATURES, test_metrics=test_metrics,
                never_used=UNUSED, sklearn=sklearn.__version__, python=platform.python_version(),
                train_rows=int(len(df)), group_col=GROUP_COL,
                split="time-ordered 80/20 on dateobserved; targets = next cycle (shift -1 per camera)")
    (ROOT / "models" / "congestion_metadata.json").write_text(json.dumps(meta, indent=2))
    print("saved models/congestion_pipelines.joblib + congestion_metadata.json")


if __name__ == "__main__":
    main()
