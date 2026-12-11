# Prompt Log: High-Stakes Constrained Interactions

Project: Corporate Financial Distress Forecasting  
Notebook: `notebooks/ProjectML.ipynb`  
Dataset: `data/financial_distress.csv` (`3,672` rows, `86` columns, `422` companies, `Time` 1–14)

This log documents 6 high-stakes LLM interactions (2 by Vishwaraj Shabadi, 4 by Dan Cohen-Scali) covering data leakage boundaries, statistical assumptions, model selection, and verification checks.

---

## Prompt 1: Within-Company Panel Alignment, Chronological Splits & Train-Only Pruning (Vishwaraj Shabadi)

**Phase:** Week 2 — Data preparation, target alignment, and leakage boundaries.

**Initial bare prompt (rejected):**
> "Shift the Financial Distress column by 1 step to predict next period distress, split 80/20 into train and test, and drop highly correlated features."

**Why the bare prompt was insufficient:**  
It produced a global `shift(-1)` across company boundaries (corrupting all 422 terminal company rows), a random `train_test_split(..., shuffle=True)` mixing future periods into training, and a full-dataset correlation matrix leaking validation/test statistics (see `AI_AUDIT.md`, Flaws 1, 2, and 4).

**Constrained prompt:**
> "Dataset schema: `data/financial_distress.csv` with `3,672` rows, `422` companies (`Company`), discrete periods `Time` in `1..14`, continuous target `Financial Distress` (distress threshold `<= -0.50`), categorical code `x80` (37 categories), and 82 numerical predictors `x1..x83` (excluding `x80`).  
> 1. Sort by `['Company', 'Time']`, construct `target_next = df.groupby('Company')['Financial Distress'].shift(-1)` and `time_next = df.groupby('Company')['Time'].shift(-1)`, and keep ONLY consecutive within-company transitions (`time_next - Time == 1`). Print row count and distressed share.  
> 2. Partition strictly chronologically on `Time`: Train `Time <= 9`, Validation `10 <= Time <= 11`, Test `Time >= 12`. Add explicit `assert train_df['Time'].max() < val_df['Time'].min() < test_df['Time'].min()`.  
> 3. Compute pairwise Pearson `|r| > 0.98` collinearity diagnostics strictly on `train` numerical columns only (never touching validation or test), and separate `x81` (lagged score `y(t-1)`) from the Week 2 period-`t` baseline so Week 3 can isolate temporal feature gains cleanly. Fallback: if any alignment check fails or non-consecutive jumps remain, halt."

**What we verified:**
- Output confirmed `3,250` valid `(t -> t+1)` transitions (`120` distressed, `3.69%`), with `3,250/3,250` within-company checks passing and `0` pairs already in distress at `t`.
- Strict chronological split confirmed (`Train <= 9`: `2,228` rows / `89` distressed; `Val 10–11`: `496` rows / `12` distressed; `Test >= 12`: `526` rows / `19` distressed).
- Train-only `|r| > 0.98` audit identified `19` collinear pairs (e.g., `x23/x50`, `x75/x76`, `x68/x76`); predictors were retained under Ridge L2 / tree regularization while `x81` was confirmed 100% identical to `y(t-1)` and held out for Week 3.

---

## Prompt 2: Categorical Encoding, Heavy-Tail Outlier Clipping & Imbalanced Early-Warning Metrics (Vishwaraj Shabadi)

**Phase:** Week 2 — Preprocessing pipeline, Ridge baseline diagnostics, and evaluation metrics.

**Initial bare prompt (rejected):**
> "Standardize all features `x1..x83`, fit a Ridge regression baseline, and report RMSE on the validation set."

**Why the bare prompt was insufficient:**  
It treated nominal code `x80` as continuous, fitted the scaler before splitting, evaluated only global RMSE (masking 2.42% distressed class performance), and left heavy-tail financial ratios unclipped, causing linear predictions on unseen periods to blow up (see `AI_AUDIT.md`, Flaws 3, 4, and 5).

**Constrained prompt:**
> "Build a scikit-learn `Pipeline` + `ColumnTransformer` fitted exclusively on `X_train` (never on `X_val` or `X_test`):  
> 1. Encode `x80` (37 nominal integer codes) with `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.  
> 2. For the 82 numerical inputs (`81` numerical predictors `x1..x83` excluding `x80, x81`, plus current-period `Financial Distress(t)` — yielding `83` total Week 2 inputs with `x80`, i.e., `X_train: (2228, 83)`), cap extreme heavy-tail outliers using training-fitted 1st–99th percentiles (`low`, `high` via `FunctionTransformer` / `ClipOutliers`) BEFORE `StandardScaler()` inside the pipeline. Fallback: if validation RMSE exceeds naive persistence (`y_hat(t+1) = y_t`), inspect extreme residuals and outlier companies.  
> 3. Implement `evaluate(y_true, y_pred)` reporting BOTH continuous metrics (`MAE`, `RMSE`, `MAE distressed`) AND imbalanced early-warning metrics at `<= -0.50` (`PR-AUC` using `-y_pred`, `Precision`, `Recall`, `F1`), benchmarking Persistence against Ridge across `alpha in [0.1, 1, 10, 100, 1000]`."

**What we verified:**
- Training-fitted 1%–99% clipping + `StandardScaler()` stabilized Ridge across the grid (`alpha = 0.1` selected by lowest validation MAE `0.9557`, narrowly ahead of `alpha = 100` at `0.9560`): `MAE = 0.956`, `RMSE = 1.395`, `MAE distressed = 0.886`, `PR-AUC = 0.413`, `F1 = 0.385` (5/12 distressed caught), beating Persistence on overall `MAE` (`1.139`, or `0.886` excluding extreme Company 282 with score `128.4`) and `RMSE` (`5.875`).

---

## Prompt 3: Questioning the Validation Scheme on Panel Data (Dan Cohen-Scali)

**Phase:** Week 3 — Checking that cross-validation matched panel forecasting without future leakage.

**Prompt (original):**
> « t'as fait un groupKfold pour chaque entreprise ou on en avait pas besoin »

**Translation:** "Did you use a GroupKFold by company, or did we not need one?"

**Constraints imposed:**  
The validation scheme had to match our one-step-ahead forecasting question (`t -> t+1` for followed firms) and could never allow a model to train on future periods to predict earlier ones.

**What we verified & kept:**
- No `GroupKFold`. Because macroeconomic-like variables are shared across all companies within a period, a company-only split mixes time periods (training on periods 10–14 and validating on 2–5), introducing severe temporal leakage.
- Kept strictly chronological expanding-window / walk-forward folds (`target_period < p` to validate on `p`).
- Noted company-disjoint + chronological splitting as a Week 4 robustness check for generalization to unseen companies.

---

## Prompt 4: Rejecting an Unjustified Averaging Ensemble (Dan Cohen-Scali)

**Phase:** Week 3 — Model selection audit.

**Prompt (original):**
> « et il y a un probleme avec le avrage de 3 models pourquoi tu fais ça »  
> « je ne fais pas le lab6 mais le projet »

**Translation:** "And there is a problem with the average of 3 models. Why are you doing that?" / "I am not doing Lab 6 but the project."

**Constraints imposed:**  
Every candidate model must directly answer the corporate distress forecasting question and improve upon standalone models; copying an ensemble exercise from another lab is not a valid justification.

**What we verified & kept:**
- In that earlier pre-removal draft, the equal-weight `VotingRegressor` (Ridge + Random Forest + gradient boosting) degraded validation MAE compared to Random Forest alone because the weaker linear model pulled the average down.
- Removed the ensemble from the notebook and report (`AI_AUDIT.md`, Flaw 7).

---

## Prompt 5: End-to-End Leakage Verification & Perturbation Tests (Dan Cohen-Scali)

**Phase:** Week 3 — Auditing temporal feature construction and walk-forward backtest.

**Prompt (original):**
> « quand tu dit supprimer en quoi les information ne restent ils pas en memoire et n'y aurait il pas du data leakage dans ce cas »  
> « vérifie bien qu'il n'y a plus aucun data leakage »

**Translation:** "When you say 'delete', how does the information not stay in memory, and wouldn't there be data leakage in that case?" / "Check carefully that there is no data leakage left."

**Constraints imposed:**
- Every step (feature construction, preprocessing, hyperparameter tuning, epoch selection, thresholding) must strictly obey: *a model predicting period `c` may only use periods `< c`*.
- Leakage absence must be proven empirically via perturbation tests, not merely asserted.

**What we verified & kept:**
- Caught and fixed two leaks: full-training-set top-5 correlation feature selection and reusing globally tuned hyperparameters inside the backtest (`AI_AUDIT.md`, Flaws 8 and 9).
- Ran two future-perturbation tests on a separate copy of the data (replacing future periods with random noise):
  - Replacing periods 13–14 left all validation and backtest results identical (max numerical diff `3.6e-15`).
  - Replacing periods `>= 10` left backtest predictions for periods 6–10 identical, while control predictions for `>= 10` changed as expected.

---

## Prompt 6: Checking Consistency with Week 2 Commitments (Dan Cohen-Scali)

**Phase:** Week 3 — Pre-submission methodological alignment audit.

**Prompt (original):**
> « est ce que je suis toujours en coherence avec le week 2 ou j'ai oublié quelque chose »

**Translation:** "Am I still consistent with Week 2, or did I forget something?"

**Constraints imposed:**  
Every commitment made in the Week 2 deliverable ("Next steps") had to be audited line-by-line against the Week 3 notebook and report.

**What we verified & kept:**
- Verified full coverage of Week 2 commitments: causal temporal features (changes, rolling mean, `x81` separation), Random Forest, unweighted & weighted XGBoost, PyTorch GRU (3-period sequences), walk-forward backtest (periods 6–12, 63 distress events), alert-threshold calibration, and consistent splits/metrics.
- Flagged for Week 4: `Ridge (+temporal)` hits the upper grid boundary (`alpha = 1000`) inherited from Week 2 and should be checked with an expanded grid if retained.


---

## Week 4 AI-Assisted Scope Disclosure (Both Team Members)

In accordance with the course governance policy on full AI disclosure, generative AI tools were also used as engineering and drafting accelerators during Week 4 for:
- Designing and executing the Week 4 diagnostic cells in `notebooks/ProjectML.ipynb` (Cells 29–32): macro-drift ablation (`x68, x75, x76`), 2,000-resample bootstrap 95% confidence intervals, company-disjoint + chronological robustness check, and the expanded Ridge `alpha` grid check.
- Drafting and formatting the LaTeX scientific report (`report/Report_CohenScali_Shabadi.tex`, compiled to `report/Report_CohenScali_Shabadi.pdf`) and performing the final cross-deliverable coherence audit.

All Week 4 metrics, confidence intervals, citations (`Cho et al., 2014`, `Chung et al., 2014`, `Chen & Guestrin, 2016`, `Breiman, 2001`, `Ruta et al., 2025`), and data claims were independently audited and verified against `data/financial_distress.csv` and executed notebook outputs.
