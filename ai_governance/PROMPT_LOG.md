# Design & Specification Log

Project: Corporate Financial Distress Forecasting  
Notebook: `notebooks/ProjectML.ipynb`  
Dataset: `data/financial_distress.csv`

This log records the high-stakes methodological specifications, leakage boundaries, and validation checks established during Week 1 and Week 2.

---

## Spec 1: Within-Company Panel Alignment (`t -> t+1`)

- **Scope:** Target construction and consecutive-period filtering in `notebooks/ProjectML.ipynb`.
- **Specification:**
  - Sort the raw panel (`3,672` rows, `422` companies, `Time` 1–14) by `["Company", "Time"]`.
  - Compute `target_next = df.groupby("Company")["Financial Distress"].shift(-1)` and `time_next = df.groupby("Company")["Time"].shift(-1)`.
  - Retain only rows where `target_next` is non-null and `time_next - Time == 1`.
- **Rationale & Validation Check:** Prevents shifting the terminal observation of one company onto the initial observation of the next company, and excludes non-consecutive time jumps. Verified output: `3,250` valid `(t -> t+1)` transitions, with `120` transitions (`3.69%`) having `target_next <= -0.50`.

---

## Spec 2: Chronological Splitting & Leakage Boundaries

- **Scope:** Train / validation / test partitioning and train-only feature pruning.
- **Specification:**
  - Partition strictly on observation period `t`:
    - Train (`Time <= 9`, predicting `t+1` in 2–10): `2,228` rows, `89` distressed (`3.99%`)
    - Validation (`10 <= Time <= 11`, predicting `t+1` in 11–12): `496` rows, `12` distressed (`2.42%`)
    - Test (`Time >= 12`, predicting `t+1` in 13–14): `526` rows, `19` distressed (`3.61%`)
  - Assert `train_df["Time"].max() < val_df["Time"].min() < test_df["Time"].min()`.
  - Compute pairwise absolute Pearson correlations (`|r| > 0.98`) exclusively on `train_df[num_cols_raw]`.
- **Rationale & Validation Check:** Prevents future observations from leaking into earlier training periods or into collinearity selection. Verified that `8` redundant columns (`['x13', 'x16', 'x32', 'x35', 'x38', 'x50', 'x52', 'x76']`) are dropped, leaving `74` numerical predictors (`75` numerical inputs including `Financial Distress(t)`).

---

## Spec 3: Categorical Encoding (`x80`) and Outlier / Scaling Choices

- **Scope:** `ColumnTransformer` preprocessing inside the scikit-learn `Pipeline`.
- **Specification:**
  - Encode `x80` (`37` distinct integer codes) with `OneHotEncoder(handle_unknown="ignore")` fitted on `X_tr` only.
  - Keep `RobustScaler()` fitted on `X_tr` only for numerical inputs, and compare the unclipped baseline against a training-fitted `QuantileClipper(0.01, 0.99)` prior to `RobustScaler()`.
- **Rationale & Validation Check:** Treating `x80` as numeric imposes a false ordinal scale. Leaving heavy-tail numerical features unclipped causes extreme validation values (e.g., `x31` reaching `167,000,000` in validation vs. `180,730` at the training 99th percentile) to scale to `8.26e6`, inflating unclipped Ridge (`alpha=10`) validation RMSE to `55.8910`. Training-fitted 1%–99% clipping reduces validation RMSE to `1.4010` (`alpha=10`) and `1.3536` (`alpha=100`).

---

## Spec 4: Dual Regression and Early-Warning Evaluation Metrics

- **Scope:** Validation scoring function (`score_model`) in `notebooks/ProjectML.ipynb`.
- **Specification:**
  - Continuous regression metrics: `MAE` and `RMSE` on `target_next`.
  - Early-warning classification metrics at the `-0.50` threshold (`y_true <= -0.50` vs. `y_pred <= -0.50`, ranking score `-y_pred`): `PR-AUC`, `Recall`, `Precision`, and `F1`.
  - Benchmark all trained models against the naive persistence baseline (`y_hat(t+1) = Financial Distress(t)`).
- **Rationale & Validation Check:** Because distressed transitions are rare (`2.42%` in validation, `3.69%` overall shifted), global `MAE`/`RMSE` alone can mask poor distress detection. Pairing continuous error with `-0.50` threshold metrics makes the recall/precision trade-off explicit.

---

## Spec 5: Causal Temporal Feature Engineerin

- **Scope:** Within-company lag, delta, and rolling features in `notebooks/ProjectML.ipynb`.
- **Specification:**
  - Select the top `5` numerical predictors most correlated with `target_next` exclusively on `train_df` (`['x81', 'x10', 'x25', 'x48', 'x2']`).
  - Sort by `["Company", "Time"]` and compute strictly causal features up to `t`: `has_lag1`, `obs_count`, `fd_lag1`, `fd_delta1`, `fd_roll3_mean`, `fd_roll3_std`, and `delta1` for the top `5` predictors, resetting deltas to `0.0` when `Time - Time(prev) != 1`.
  - Keep `test_w3` (`Time >= 12`) untouched during feature selection and validation.
- **Rationale & Validation Check:** Prevents future values or validation correlations from leaking into feature construction. Verified `11` new temporal features (`87` total inputs), improving Ridge (`alpha=100`) validation `PR-AUC` from `0.4008` to `0.4480`.

---

## Spec 6: Non-Linear Models, Imbalance Weighting & Threshold Calibration

- **Scope:** Model comparison, overfitting diagnostics, and validation threshold sweep in `notebooks/ProjectML.ipynb`.
- **Specification:**
  - Compare `Ridge (+temporal)`, `RandomForestRegressor`, `HistGradientBoostingRegressor` (unweighted vs. `5x` sample weight on `target_next <= -0.50`), `VotingRegressor`, and `MLPRegressor` (outside-course neural baseline) on `val_w3` (`10 <= Time <= 11`).
  - Report both Train (`Time <= 9`) and Validation (`10 <= Time <= 11`) metrics to diagnose overfitting.
  - Sweep early-warning thresholds (`-0.50` to `0.05`) on validation predictions only.
- **Rationale & Validation Check:** Regression models trained on imbalanced data (`3.99%` distressed in train) under-predict `-0.50` crossings. Weighting distressed rows `5x` in `HistGBR` raises validation recall from `0.1667` to `0.6667` (`F1 = 0.4444`), and sweeping the `Ridge (+temporal)` threshold to `0.05` reaches `Recall = 0.6667` (`F1 = 0.4571`) without touching the test set.
