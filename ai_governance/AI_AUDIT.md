# Methodological Audit: Flaws Caught During Review

Project: Corporate Financial Distress Forecasting  
Pipeline: `notebooks/ProjectML.ipynb`  
Dataset: `data/financial_distress.csv`

This document logs concrete methodological and coding flaws caught during initial draft reviews in Week 1 and Week 2, how each issue was identified, and how it was fixed in the pipeline.

---

## Flaw 1: Random row-level train/test split causing temporal leakage

**Phase:** Week 2, data splitting strategy

**What the initial draft produced:**  
A standard `train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)` at the row level.

**How it was detected:**  
Because the dataset is a panel of 422 companies tracked across periods `Time = 1..14`, shuffling rows randomly mixes future periods of a firm into the training set while leaving earlier periods in validation and test. Inspecting `Time` ranges across splits showed full overlap from period 1 to 14.

**Impact if not caught:**  
The model would use future observations to predict earlier periods of the same company, artificially inflating validation metrics and invalidating any real-world forecasting claim.

**Fix:**  
Replaced the random split with a strict chronological split based on period `t`:
- Train: `Time <= 9` (predicting `t+1` in 2–10; `2,228` rows, `89` distressed, `3.99%`)
- Validation: `10 <= Time <= 11` (predicting `t+1` in 11–12; `496` rows, `12` distressed, `2.42%`)
- Test: `Time >= 12` (predicting `t+1` in 13–14; `526` rows, `19` distressed, `3.61%`)

Added explicit assertions (`train_df["Time"].max() < val_df["Time"].min() < test_df["Time"].min()`) in `notebooks/ProjectML.ipynb` so temporal overlap cannot happen silently.

---

## Flaw 2: Shifting the target across company boundaries

**Phase:** Week 2, panel alignment (`t -> t+1`)

**What the initial draft produced:**  
Running `df["target_next"] = df["Financial Distress"].shift(-1)` directly on the DataFrame without grouping by company or checking consecutive periods.

**How it was detected:**  
By inspecting the last row of each company group after shifting: the final period of Company 1 was assigned the first-period `Financial Distress` score of Company 2, and non-consecutive time steps were not checked.

**Impact if not caught:**  
All 422 terminal company rows—including most distressed observations, since distressed firms typically stop appearing after entering distress—would have been paired with another company's healthy starting score, corrupting the target variable.

**Fix:**  
Sorted the DataFrame by `["Company", "Time"]`, applied the shift strictly inside each company group (`df.groupby("Company")["Financial Distress"].shift(-1)`), and filtered to keep only valid consecutive transitions where `time_next - Time == 1`, yielding `3,250` transitions (`120` distressed, `3.69%`).

---

## Flaw 3: Treating categorical feature `x80` as numeric and scaling before splitting

**Phase:** Week 2, preprocessing and baseline pipeline

**What the initial draft produced:**  
Passing all `x1`–`x83` columns (including `x80`) directly into `StandardScaler().fit_transform(X)` before splitting the dataset into train and validation sets.

**How it was detected:**  
Two separate checks caught this:
1. Inspecting column cardinalities and the dataset description confirmed that `x80` is a categorical code with 37 distinct categories, not a continuous ratio.
2. Reviewing the pipeline order showed that fitting the scaler on the entire matrix `X` leaked validation and test distribution statistics into the training features, while `StandardScaler` was also sensitive to extreme upper-tail outliers in the financial indicators.

**Impact if not caught:**  
Imposing an arbitrary numeric ordering on `x80` distorts linear regression weights, global scaling introduces preprocessing leakage, and extreme outliers skew standardized feature scales.

**Fix:**  
Built a scikit-learn `ColumnTransformer` inside a `Pipeline` fitted strictly on `X_tr`:
- `RobustScaler()` for the numerical features
- `OneHotEncoder(handle_unknown="ignore")` for `x80`

---

## Flaw 4: Computing correlation-based feature pruning on the full dataset and relying only on global RMSE

**Phase:** Week 2, feature correlation analysis and baseline evaluation

**What the initial draft produced:**  
Computing `df[num_cols].corr()` on the full dataset prior to splitting to drop collinear features, and evaluating the Ridge baseline using only overall RMSE.

**How it was detected:**  
During the leakage audit, computing feature selection statistics on validation and test rows violates strict out-of-time evaluation. In addition, because distressed observations represent only `3.69%` of shifted transitions (`2.42%` in validation), overall RMSE is dominated by healthy periods and does not show whether the model actually flags upcoming distress (`<= -0.50`).

**Impact if not caught:**  
Feature selection would leak future correlation structure into training, and a model could achieve low global RMSE while missing nearly all distressed firms (as seen with the naive persistence baseline).

**Fix:**  
Restricted the correlation matrix calculation (`|r| > 0.98`) strictly to `train_df[num_cols_raw]`, which drops the exact `8` redundant columns `['x13', 'x16', 'x32', 'x35', 'x38', 'x50', 'x52', 'x76']` and leaves `74` numerical predictors (`75` numerical inputs including `Financial Distress`). Updated `score_model` in `notebooks/ProjectML.ipynb` to report both continuous regression metrics (`MAE`, `RMSE`) and thresholded early-warning metrics (`PR-AUC`, `Recall`, `Precision`, `F1` at `<= -0.50`) alongside the persistence baseline.

---

## Flaw 5: Extreme upper-tail outlier blow-up under unclipped `RobustScaler`

**Phase:** Week 2, Ridge baseline validation diagnostics

**What the initial draft produced:**  
Using `RobustScaler()` alone on the `75` numerical inputs caused Ridge (`alpha=10.0`) validation RMSE to spike to `55.8910` (`MAE = 5.2233`, `PR-AUC = 0.1880`), much worse than naive persistence (`RMSE = 5.8749`).

**How it was detected:**  
Inspecting the largest validation residuals and scaled feature magnitudes showed that `RobustScaler` divides by the training IQR without bounding extreme values. In the validation split, `x31` reaches `167,000,000.00` against a training 99th percentile of `180,730.00` (`|RobustScaled| = 8,258,413.70`), `x12` reaches `1,450,120.57` scaled, and `x39` reaches `960,769.42` scaled. That single heavy-tail observation (`Company 166, Time 11`) drove a Ridge prediction of `1,239.3599` against an actual score of `0.2242`.

**Impact if not caught:**  
Linear model predictions on unseen periods can explode by orders of magnitude whenever a single ratio exhibits a heavy-tail spike, destroying both RMSE and ranking stability.

**Fix:**  
Added a training-fitted `QuantileClipper(lower=0.01, upper=0.99)` transformer ahead of `RobustScaler()` in `notebooks/ProjectML.ipynb` while keeping the unclipped baseline documented for comparison. With 1%–99% training-fitted clipping, Ridge validation RMSE drops from `55.8910` to `1.4010` at `alpha=10.0` (`MAE = 1.0051`, `PR-AUC = 0.4037`, `Recall = 0.0833`, `Precision = 1.0000`, `F1 = 0.1538`) and `1.3536` at `alpha=100.0` (`MAE = 0.9424`, `PR-AUC = 0.4008`, `Recall = 0.0833`, `Precision = 1.0000`, `F1 = 0.1538`).

---

## Flaw 6: Selecting lag features using full-panel correlations and centered rolling windows

**Phase:** Week 3, temporal feature engineering

**What the initial draft produced:**  
Computing `df_panel[num_cols].corrwith(df_panel["target_next"])` across all 3,250 rows to pick top lag predictors, and using `rolling(3, center=True).mean()` for smoothing `Financial Distress`.

**How it was detected:**  
Reviewing the temporal feature block showed two issues: (1) computing target correlations on the full panel uses validation (`Time 10–11`) and test (`Time 12–13`) outcomes to choose features, and (2) `center=True` peeks at `t+1` when computing the rolling mean at `t`.

**Impact if not caught:**  
`t+1` target leakage would enter directly into `fd_roll3_mean`, inflating validation metrics and invalidating out-of-time forecasting.

**Fix:**  
Restricted `corrwith(train_df["target_next"])` strictly to `train_df` (`['x81', 'x10', 'x25', 'x48', 'x2']`), replaced centered windows with causal `rolling(3, min_periods=1)` inside `groupby("Company")`, and gated `lag1`/`delta1` on `(Time - prev_Time) == 1`.

---

## Flaw 7: Tuning alert thresholds on test data and leaving MLPRegressor unclipped

**Phase:** Week 3, model evaluation and threshold calibration

**What the initial draft produced:**  
Evaluating the `-0.50` threshold sweep on `test_df` (`Time >= 12`) and feeding raw unclipped `RobustScaler` features into `MLPRegressor`.

**How it was detected:**  
Checking split boundaries caught `test_df` being used for threshold selection, and inspecting `MLPRegressor` inputs showed that the same `x31` / `x12` validation spikes from Week 2 would saturate neural activations without `QuantileClipper`.

**Impact if not caught:**  
Threshold selection on `test_df` leaks test labels into the decision rule, and unclipped extreme ratios destabilize neural network predictions.

**Fix:**  
Locked `test_w3` out of all Week 3 cells, ran the threshold sweep strictly on `val_w3` (`Time 10–11`), and routed `MLPRegressor` through `make_linear_prep` (`QuantileClipper(0.01, 0.99)` + `RobustScaler` + `OneHotEncoder`).
