# AI Audit: Concrete Flaws Caught & Corrected

Project: Corporate Financial Distress Forecasting  
Pipeline: `notebooks/ProjectML.ipynb`  
Dataset: `data/financial_distress.csv`

This document logs 9 substantive methodological and coding flaws caught in AI-assisted drafts across Weeks 1–3 (5 caught by Vishwaraj Shabadi in Weeks 1–2; 4 caught by Dan Cohen-Scali in Week 3), with root-cause analysis and verified fixes.

---

## Flaw 1: Random row-level train/test split causing temporal leakage

- **Caught by:** Vishwaraj Shabadi (Week 2 — data splitting strategy)
- **What the AI draft produced:** A standard `train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)` at the row level.
- **How it was detected:** Because the dataset is a panel of 422 companies tracked across periods `Time = 1..14`, shuffling rows randomly mixes future periods of a firm into the training set while leaving earlier periods in validation and test. Inspecting `Time` ranges across splits showed full overlap from period 1 to 14.
- **Impact if not caught:** The model would use future observations to predict earlier periods of the same company, artificially inflating validation metrics and invalidating any real-world forecasting claim.
- **Verified fix:** Replaced the random split with a strict chronological split based on period `t` (`Train: Time <= 9`, `2,228` rows / `89` distressed; `Validation: 10 <= Time <= 11`, `496` rows / `12` distressed; `Test: Time >= 12`, `526` rows / `19` distressed) and added explicit assertions (`train_df["Time"].max() < val_df["Time"].min() < test_df["Time"].min()`) in `notebooks/ProjectML.ipynb`.

---

## Flaw 2: Shifting the target across company boundaries

- **Caught by:** Vishwaraj Shabadi (Week 2 — panel alignment `t -> t+1`)
- **What the AI draft produced:** Running `df["target_next"] = df["Financial Distress"].shift(-1)` directly on the DataFrame without grouping by company or checking consecutive periods.
- **How it was detected:** Inspecting the last row of each company group after shifting showed that the final period of Company 1 was assigned the first-period `Financial Distress` score of Company 2, and non-consecutive time steps were not checked.
- **Impact if not caught:** All 422 terminal company rows—including most distressed observations, since distressed firms typically stop appearing after entering distress—would have been paired with another company's healthy starting score, corrupting the target variable.
- **Verified fix:** Sorted by `["Company", "Time"]`, applied `df.groupby("Company")["Financial Distress"].shift(-1)`, and filtered strictly to consecutive transitions (`time_next - Time == 1`), yielding `3,250` valid transitions (`120` distressed, `3.69%`).

---

## Flaw 3: Treating categorical feature `x80` as numeric and scaling before splitting

- **Caught by:** Vishwaraj Shabadi (Week 2 — preprocessing pipeline)
- **What the AI draft produced:** Passing all `x1`–`x83` columns (including `x80`) directly into `StandardScaler().fit_transform(X)` before splitting into train and validation sets.
- **How it was detected:** Column cardinality checks confirmed `x80` is a nominal categorical code with 37 distinct categories, and pipeline order review showed that fitting the scaler on full `X` leaked validation/test statistics into training.
- **Impact if not caught:** Imposing an arbitrary ordinal scale on `x80` distorts linear weights, global scaling introduces preprocessing leakage, and extreme financial ratio outliers skew standardized scales.
- **Verified fix:** Built a scikit-learn `ColumnTransformer` inside a `Pipeline` fitted strictly on `X_tr`: `OneHotEncoder(handle_unknown="ignore")` for `x80` and `RobustScaler()` for numerical features.

---

## Flaw 4: Full-dataset correlation pruning and relying solely on global RMSE

- **Caught by:** Vishwaraj Shabadi (Week 2 — feature selection and baseline evaluation)
- **What the AI draft produced:** Computing `df[num_cols].corr()` on the full dataset prior to splitting to drop collinear features, and evaluating the Ridge baseline using only global RMSE.
- **How it was detected:** Leakage audit flagged that computing correlation statistics on validation/test rows violates out-of-time evaluation; class-balance audit (`3.69%` distressed overall, `2.42%` in validation) showed global RMSE is dominated by healthy periods.
- **Impact if not caught:** Feature pruning would leak future correlation structure into training, and a model could achieve low RMSE while missing nearly all distressed firms.
- **Verified fix:** Restricted `|r| > 0.98` correlation pruning strictly to `train_df[num_cols_raw]` (dropping `['x13', 'x16', 'x32', 'x35', 'x38', 'x50', 'x52', 'x76']`, leaving `74` numerical predictors) and updated `score_model` to report both continuous (`MAE`, `RMSE`) and `-0.50` early-warning metrics (`PR-AUC`, `Recall`, `Precision`, `F1`).

---

## Flaw 5: Extreme upper-tail outlier blow-up under unclipped `RobustScaler`

- **Caught by:** Vishwaraj Shabadi (Week 2 — Ridge baseline validation diagnostics)
- **What the AI draft produced:** Using `RobustScaler()` alone on the `75` numerical inputs caused Ridge (`alpha=10.0`) validation RMSE to spike to `55.8910` (`MAE = 5.2233`, `PR-AUC = 0.1880`), much worse than naive persistence (`RMSE = 5.8749`).
- **How it was detected:** Residual and scaled-magnitude inspection showed `x31` reaching `167,000,000.00` in validation (`Company 166, Time 11`) vs. a training 99th percentile of `180,730.00` (`|RobustScaled| = 8,258,413.70`), driving a single Ridge prediction of `1,239.3599` against an actual score of `0.2242`.
- **Impact if not caught:** Linear predictions on unseen periods explode by orders of magnitude whenever a single ratio exhibits a heavy-tail spike.
- **Verified fix:** Added a training-fitted `QuantileClipper(lower=0.01, upper=0.99)` ahead of `RobustScaler()`, reducing Ridge validation RMSE from `55.8910` to `1.4010` (`alpha=10.0`, `MAE = 1.0051`, `PR-AUC = 0.4037`) and `1.3536` (`alpha=100.0`, `MAE = 0.9424`, `PR-AUC = 0.4008`).

---

## Flaw 6: Week 2 plan not followed

- **Caught by:** Dan Cohen-Scali (Week 3 — modeling architecture)
- **What the AI draft proposed:** Replacing XGBoost with `HistGradientBoostingRegressor`, dropping the GRU, and calibrating the alert threshold on the validation set instead of a rolling-origin backtest.
- **How it was detected:** Comparing the proposal against the "Next steps" section of our Week 2 report, which explicitly committed to Random Forest, XGBoost, a GRU, a rolling-origin backtest, and threshold calibration.
- **Impact if not caught:** Week 3 would have contradicted our submitted Week 2 plan, and the alert threshold would have been calibrated on only 12 validation distress events.
- **Verified fix:** Kept the planned architecture: unweighted and weighted XGBoost, a PyTorch GRU over the last 3 periods of each company, and a walk-forward backtest over target periods 6–12 (63 distress events).

---

## Flaw 7: Unjustified averaging ensemble

- **Caught by:** Dan Cohen-Scali (Week 3 — model comparison)
- **What the AI draft proposed:** Including an equal-weight `VotingRegressor` of Ridge, Random Forest, and gradient boosting as a candidate model.
- **How it was detected:** On validation, the average performed worse than Random Forest alone (`MAE 0.895` vs. `0.877`) and answered no project question (`PROMPT_LOG.md`, Prompt 4).
- **Impact if not caught:** A worse, unjustified model carried over from another lab would have cluttered the model comparison.
- **Verified fix:** Removed the ensemble; no other results changed.

---

## Flaw 8: Data leakage through target-based feature selection

- **Caught by:** Dan Cohen-Scali (Week 3 — temporal feature engineering)
- **What the AI draft proposed:** Building period-over-period change features only for the top 5 variables most correlated with `y_next` across the entire training set (target periods 2–10):
  ```python
  corr_with_target = train[num_cols].corrwith(train["y_next"]).abs()
  top5 = corr_with_target.sort_values(ascending=False).index[:5].tolist()
  ```
- **How it was detected:** Reviewing the order of operations (`PROMPT_LOG.md`, Prompt 5): correlation selection saw target periods 7–10, which the internal time-based tuning folds were supposed to predict out-of-sample.
- **Impact if not caught:** Hyperparameter tuning folds would have leaked target information from the periods being validated.
- **Verified fix:** Removed target-dependent selection completely; computed causal `t - (t-1)` changes for all 79 numerical measures without consulting `y_next`.

---

## Flaw 9: Data leakage through hyperparameters reused in the walk-forward backtest

- **Caught by:** Dan Cohen-Scali (Week 3 — walk-forward backtesting)
- **What the AI draft proposed:** Refitting models at each backtest origin while reusing hyperparameters tuned once on training folds 7–10 (or validation for Ridge), meaning earlier backtest origins used hyperparameters informed by later periods.
- **How it was detected:** Auditing every step against the strict causality rule *"a model predicting period `c` may only use periods `< c`"* (`PROMPT_LOG.md`, Prompt 5).
- **Impact if not caught:** Backtest comparisons and alert-threshold selection would have been optimistically biased toward tuned models.
- **Verified fix:** Implemented full walk-forward tuning so every model (including Ridge `alpha` and GRU epochs) is tuned and trained strictly on target periods `< c`. Verified via two future-perturbation tests on a separate data copy: replacing periods 13–14 left all validation/backtest results identical (max diff `3.6e-15`), and replacing periods `>= 10` left backtest predictions for periods 6–10 identical while control predictions changed.
