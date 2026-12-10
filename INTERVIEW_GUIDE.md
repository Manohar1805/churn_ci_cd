# Interview prep guide (3 years' experience)

At 3 YOE interviewers stop asking "what is overfitting" and start asking **"what did you do, why, and what went wrong?"**
Use this project as your story. Every section: *where it is in the code -> what to be able to say -> questions*.

---
## 0. The 60-second project pitch (memorise the shape)
"I built a churn model for a telecom. Data was messy: missing values, outliers, duplicates and a leakage column.
I put cleaning, feature engineering, encoding and the model into **one sklearn Pipeline** so training and serving
share identical logic. The classes are imbalanced (18%), so I chose **PR-AUC** over accuracy, picked the
threshold from **out-of-fold** predictions, and checked calibration. Final test ROC-AUC 0.79 / PR-AUC 0.47 vs a 0.185 baseline.
I served it with **FastAPI** with pydantic validation, tests and a Docker image. I also hit a real train/serve skew bug (see section 8)."

---
## 1. Problem framing  (not in code, but asked first)
- Business goal -> ML goal -> metric -> action. Churn model is only useful if someone *acts* (retention offer). Offer costs money, so **threshold = cost trade-off**, not 0.5.
- Qs: How do you decide ML is even needed? What is the cost of FP vs FN here? How would you measure business impact (A/B test, uplift modelling)? What is the prediction horizon, and is the label defined without leakage?

## 2. Data quality & EDA  (`generate_data.py`, `train.py: load`)
| Trap | Handling here | Why |
|---|---|---|
| Duplicate rows | `drop_duplicates()` before split | dups across train/test inflate score |
| Leakage column `cancel_reason` | dropped in `load()` | only exists after churn |
| Missing (MCAR `age`, MAR `data_usage_gb`) | median impute + **missing indicator** | MAR missingness is itself signal |
| Outliers (monthly_charges x10) | cap in `CleanAndEngineer` | data error, keep the row |
| Dirty casing | `.str.title()` | otherwise OHE makes 2 categories |
- Qs: MCAR vs MAR vs MNAR? When drop vs impute? Mean vs median? How do you detect leakage (feature importance too good to be true, one feature with AUC ~1, time-travel)? Can you impute before splitting? (**No: fit imputer on train only.**)

## 3. Feature engineering  (`features.py`)
Implemented: ratios (`calls_per_month`, `charge_gap`), log transform (`log_data_usage`), date parts, binary flags/bins (`is_new_customer`, `inactive_30d`), missing indicators, one-hot, ordinal (`contract`), **target encoding** for 50-level `city` (cross-fitted internally, so no leakage).
- Qs:
  - One-hot vs ordinal vs target vs frequency vs hashing encoding: when each? Why does naive target encoding leak and how does `TargetEncoder(cv=...)` fix it?
  - Do trees need scaling? Linear models/KNN/SVM/NN? (trees: no; others: yes)
  - Why log-transform? (skew; helps linear models, not trees)
  - Cyclical encoding of month (sin/cos)? Interaction features? Binning pros/cons?
  - Feature selection: filter / wrapper / embedded (L1) / permutation importance. Multicollinearity matters for coefficients, little for trees' predictions.
- **Exercise:** add `tenure_x_contract`, a polynomial feature, or sin/cos month. Re-run CV. Did PR-AUC move beyond noise (compare to the +-std in `model_comparison.csv`)?

## 4. Splitting & validation  (`train.py`)
Stratified 80/20 split -> **5-fold stratified CV on train only** -> test touched **once**.
- Qs: Why stratify? When use a **time-based split** (always for anything with a time axis, since random split leaks the future; I used random here because the synthetic target isn't temporal. Say that honestly)? GroupKFold when the same customer appears multiple times? What is nested CV? Why is test-set tuning a sin?
- **Exercise:** redo the split by `signup_date` and compare the score drop.

## 5. Modelling & comparison  (`train.py` step 1-2)
Dummy -> LogReg -> RandomForest -> HistGradientBoosting -> tuned HGB (RandomizedSearchCV, scoring PR-AUC).
**Interesting finding: LogReg (0.806 AUC) beat boosted trees (0.796)** because the data is generated from a logistic process. Lesson: always run a simple baseline; complexity is not free.
- Qs: Bias-variance. Why does gradient boosting usually win on tabular data? RF vs GBM (bagging vs boosting)? What do `learning_rate`, `max_depth/leaf_nodes`, `min_samples_leaf`, `l2` do? Early stopping? Grid vs random vs Bayesian search? L1 vs L2? Why scale for LogReg? Regularisation intuition.
- Know cold: how a decision tree picks splits (Gini/entropy), how GBM fits residuals/gradients, how RF decorrelates trees.

## 6. Imbalance, metrics, threshold, calibration  (`train.py` step 3-5)
- Used `class_weight='balanced'` in LogReg/RF; metric = **PR-AUC**; threshold = max-F1 on **OOF** predictions (0.25); checked **calibration** + Brier.
- Qs:
  - Why is accuracy useless at 18% positives? Precision/recall/F1/ROC-AUC/PR-AUC: when does each mislead? (ROC-AUC looks optimistic under heavy imbalance)
  - SMOTE/oversampling vs class weights vs threshold moving? (SMOTE only inside CV folds on train, via imblearn pipeline; threshold moving is often enough and cheaper)
  - Why choose the threshold on validation/OOF and not the test set?
  - Calibration: why does it matter when you use probabilities for expected-value decisions? Platt vs isotonic?
  - Turn a model into money: expected value = p*benefit - cost; choose threshold maximising it. Lift/gain charts, top-decile capture.
- **Exercise:** pick the threshold by cost (FN = 100, FP = 10) instead of F1. How does it move?

## 7. Explainability  (`train.py` step 5)
Permutation importance (right plot in `reports/evaluation.png`): contract, tenure, monthly_charges, support calls.
- Qs: Permutation vs impurity importance (impurity is biased to high-cardinality/continuous). SHAP vs LIME. Global vs local. Correlated features confuse importance. Partial dependence/ICE. Importance != causation.
- **Exercise:** `pip install shap`, plot a waterfall for one high-risk customer.

## 8. Pipelines & the train/serve skew bug  (`features.py`, tests)
Everything lives in one `Pipeline`, so `joblib.dump(pipeline)` ships the exact preprocessing.
**War story (use it!):** the API returned 500 when `age`, `data_usage_gb`, `total_charges` were `null`. A single JSON row with `None` makes pandas create an *object* column, but training data was float, so `np.log1p` crashed. Caught by a test, fixed with `pd.to_numeric(..., errors="coerce")` inside the transformer.
- Qs: What is train/serve skew and how do you prevent it (shared code, one artifact, schema validation, tests)? What is data leakage via preprocessing (fitting scaler on all data)? Why `ColumnTransformer`? Why `handle_unknown="ignore"`?

## 9. Deployment  (`app/main.py`, `Dockerfile`)
- Model loaded **once at startup** (lifespan), not per request. Pydantic enums/ranges reject bad input with 422. `/health` for orchestrators, `/model-info` for traceability, batch endpoint, non-root user, healthcheck, **pinned sklearn version** (pickles are version-sensitive; metadata.json records versions).
- Qs:
  - Batch vs real-time vs streaming inference: how to choose? Latency/throughput budgets? Sync CPU-bound endpoint blocks the event loop; use workers/`def` endpoints/queue.
  - Pickle/joblib risks (unsafe to load untrusted; version drift) vs ONNX/MLflow models.
  - Versioning model + data + code; model registry; rollback; shadow deploy, canary, A/B.
  - Where do online features come from, and how do you guarantee they match offline (feature store)?
  - Docker basics: layers/caching (COPY requirements first), slim base, why non-root. CI/CD: tests -> build -> push -> deploy.
- **Exercise:** add an API-key header; add request logging with a request id; add a `/metrics` endpoint (Prometheus); deploy to a cloud runner.

## 10. Monitoring & MLOps  (not built yet: great stretch goals)
- **Data drift** (PSI, KS test per feature), **concept drift**, **prediction drift**, label delay (churn truth arrives months later, so monitor proxies first). Retraining triggers: schedule vs drift vs performance drop.
- Experiment tracking (MLflow is in requirements; wrap `train.py` in `mlflow.start_run()` and log params/metrics/artifact). Reproducibility: seeds, pinned deps, data versioning (DVC).
- **Exercise:** write `monitor.py` that computes PSI between `churn_raw.csv` and a shifted copy (add +20% to monthly_charges) and flags drifted features.

## 11. Testing for ML
Unit tests on transforms, schema/contract tests on the API, **behavioural tests** (loyal customer must score lower than risky one: see `test_risky_customer_scores_higher_than_loyal`), invariance tests, performance floor test in CI.

---
## 12. Fundamentals checklist (rapid-fire, be fluent)
- Linear/logistic regression: assumptions, odds ratio meaning, loss (log-loss), gradient descent variants.
- Trees/RF/GBM/XGBoost-LightGBM differences. SVM kernel intuition. KNN curse of dimensionality. Naive Bayes assumption.
- Regularisation, bias-variance, learning curves (high bias vs high variance diagnosis).
- Clustering (k-means choice of k, silhouette, DBSCAN), PCA (variance explained, when not to use).
- Regression metrics: MAE vs RMSE vs R2, MAPE pitfalls. Time series basics: stationarity, lag features, no shuffling.
- Hypothesis testing/A-B tests: p-value meaning, power, multiple testing.
- Stats: CLT, confidence interval, Bayes theorem, correlation vs causation.
- SQL (joins, window functions, group by): nearly every DS interview has some. Python/pandas: groupby, merge, apply vs vectorise, memory.
- Intro NLP/DL only if the role needs it: embeddings, transformers, fine-tuning vs RAG.

## 13. Suggested study order (about 2 weeks)
1. Read `features.py` and `train.py` line by line; be able to explain *every* line.
2. Do the exercises in sections 3, 4, 6, 7 (one per day).
3. Section 10 stretch (monitor.py + MLflow): this is what separates 3-year candidates from 1-year ones.
4. Re-do the project on a different dataset (e.g. Titanic or house prices) **without looking**, then compare with this repo.
5. Mock-answer sections 1-11 aloud; time yourself at 2 minutes each.

> Honest caveat to state in interviews: the data is synthetic, so absolute scores don't transfer; what transfers is the process.
