"""End-to-end training: load -> clean -> split -> baselines -> CV compare -> tune -> threshold
-> calibration check -> test evaluation -> explainability -> save artifacts."""
import json, platform, sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, ConfusionMatrixDisplay)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import ID_COL, LEAKY, RAW_INPUT_COLS, TARGET, make_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "churn_raw.csv", parse_dates=["signup_date"])
    n0 = len(df)
    df = df.drop_duplicates()                       # exact dups would leak across train/test
    print(f"rows {n0} -> {len(df)} after dedupe; churn rate {df[TARGET].mean():.3f}")
    return df.drop(columns=LEAKY)                   # leakage guard


def main():
    df = load()
    X, y = df[RAW_INPUT_COLS], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---- 1. baselines & model comparison (CV on TRAIN only) ----
    candidates = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1,
                                                class_weight="balanced_subsample", random_state=SEED),
        "hist_gb": HistGradientBoostingClassifier(random_state=SEED),
    }
    rows = []
    for name, est in candidates.items():
        r = cross_validate(make_pipeline(est), X_tr, y_tr, cv=cv,
                           scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"})
        rows.append(dict(model=name, roc_auc=r["test_roc_auc"].mean(), roc_auc_std=r["test_roc_auc"].std(),
                         pr_auc=r["test_pr_auc"].mean()))
        print(f"{name:14s} ROC-AUC {rows[-1]['roc_auc']:.4f} ±{rows[-1]['roc_auc_std']:.4f}  PR-AUC {rows[-1]['pr_auc']:.4f}")
    comp = pd.DataFrame(rows).round(4)
    comp.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

    # ---- 2. hyper-parameter tuning of best family ----
    search = RandomizedSearchCV(
        make_pipeline(HistGradientBoostingClassifier(random_state=SEED, early_stopping=True)),
        {"model__learning_rate": loguniform(0.02, 0.3), "model__max_leaf_nodes": randint(8, 48),
         "model__min_samples_leaf": randint(20, 200), "model__l2_regularization": loguniform(1e-3, 10),
         "model__max_iter": randint(150, 500)},
        n_iter=20, scoring="average_precision", cv=cv, random_state=SEED, n_jobs=-1)
    search.fit(X_tr, y_tr)
    best = search.best_estimator_
    best_params = {k.split('__')[1]: (int(v) if isinstance(v, (int, np.integer)) else float(v))
                   for k, v in search.best_params_.items()}
    print("best params:", best_params)
    print(f"tuned CV PR-AUC {search.best_score_:.4f}")

    # ---- 3. choose decision threshold from OUT-OF-FOLD preds (never from test) ----
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_tr, oof)
    f1s = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    threshold = float(thr[np.argmax(f1s[:-1])])
    print(f"threshold (max-F1 on OOF) = {threshold:.3f}")

    # ---- 4. final, one-time evaluation on untouched test set ----
    p_te = best.predict_proba(X_te)[:, 1]
    pred = (p_te >= threshold).astype(int)
    metrics = dict(
        roc_auc=roc_auc_score(y_te, p_te), pr_auc=average_precision_score(y_te, p_te),
        f1=f1_score(y_te, pred), brier=brier_score_loss(y_te, p_te),
        base_rate=float(y_te.mean()), threshold=threshold)
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    print("TEST:", metrics)
    print(classification_report(y_te, pred, digits=3))

    # ---- 5. plots: confusion matrix, calibration, permutation importance ----
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred)).plot(ax=ax[0], colorbar=False)
    ax[0].set_title("Confusion matrix (test)")
    fp, mp = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
    ax[1].plot(mp, fp, "o-", label="model"); ax[1].plot([0, 1], [0, 1], "--", label="perfect")
    ax[1].set(title="Calibration", xlabel="mean predicted", ylabel="observed rate"); ax[1].legend()
    pi = permutation_importance(best, X_te, y_te, scoring="average_precision",
                                n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values()
    imp.plot.barh(ax=ax[2], title="Permutation importance (PR-AUC drop)")
    plt.tight_layout(); plt.savefig(ROOT / "reports" / "evaluation.png", dpi=110)
    print("top drivers:", list(imp.sort_values(ascending=False).index[:5]))

    # ---- 6. refit on ALL data & save a versioned, self-describing artifact ----
    final = make_pipeline(HistGradientBoostingClassifier(
        random_state=SEED, early_stopping=True,
        **best_params))
    final.fit(X, y)
    joblib.dump(final, ROOT / "models" / "churn_pipeline.joblib")
    meta = dict(threshold=threshold, test_metrics=metrics, best_params=best_params,
                input_columns=RAW_INPUT_COLS, sklearn=sklearn.__version__,
                python=platform.python_version(), train_rows=int(len(X)))
    (ROOT / "models" / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print("saved models/churn_pipeline.joblib + metadata.json")


if __name__ == "__main__":
    main()
