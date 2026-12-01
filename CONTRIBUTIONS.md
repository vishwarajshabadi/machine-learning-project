# Contributions

Project: Corporate Financial Distress Forecasting (`notebooks/ProjectML.ipynb`)  
Team: Dan Cohen-Scali, Vishwaraj Shabadi

## Module Ownership and Task Breakdown

| Area | Primary Owner | Reviewer / Support | Key Deliverables & Responsibilities |
| :--- | :--- | :--- | :--- |
| **Data Loading & Panel Alignment** | Dan Cohen-Scali | Vishwaraj Shabadi | Loaded `data/financial_distress.csv` (3,672 rows, 86 columns, 422 companies, `Time` 1–14); verified 0 NaNs and 0 exact or `(Company, Time)` duplicates; implemented within-company `t -> t+1` target shifting (`groupby("Company").shift(-1)`) filtered to consecutive transitions (`time_next - Time == 1`, yielding 3,250 rows and 120 distressed outcomes). |
| **Feature Audit, Correlation & Temporal Splits** | Dan Cohen-Scali | Vishwaraj Shabadi | Audited `x80` (37-category nominal code) vs. the 82 numerical predictors; implemented chronological train/validation/test partitioning (`Time <= 9`: 2,228 rows; `10 <= Time <= 11`: 496 rows; `Time >= 12`: 526 rows) with strict temporal-order assertions; ran train-only Pearson correlation pruning (`|r| > 0.98`), dropping 8 redundant columns (`x13, x16, x32, x35, x38, x50, x52, x76`) and retaining 74 numerical predictors. |
| **Baseline & Model Evaluation** | Vishwaraj Shabadi | Dan Cohen-Scali | Built the `ColumnTransformer` + `Pipeline` preprocessing (`OneHotEncoder(handle_unknown="ignore")` for `x80`, `RobustScaler` for numerical inputs); implemented the persistence (`y_t`) and Ridge (`alpha=10.0`) baselines; diagnosed the unclipped `RobustScaler` upper-tail RMSE blow-up (`55.8910`) and added training-fitted `QuantileClipper(0.01, 0.99)` (`alpha=10.0` and `alpha=100.0`); implemented continuous (`MAE`, `RMSE`) and `-0.50` threshold (`PR-AUC`, `Recall`, `Precision`, `F1`) scoring; led Week 3 model comparisons (`RandomForest`, `HistGradientBoosting` unweighted and `5x`-weighted, `VotingRegressor`, `MLPRegressor`) and Train vs. Validation overfitting checks. |
| **Temporal Features & Error Analysis (Week 3)** | Dan Cohen-Scali | Vishwaraj Shabadi | Engineered `11` causal within-company temporal features (`has_lag1`, `obs_count`, `fd_lag1`, `fd_delta1`, `fd_roll3_mean`, `fd_roll3_std`, and top-5 train-correlated predictor deltas); conducted validation threshold sweep (`-0.50` to `0.05`) and error analysis on the `12` distressed validation transitions. |
| **Reporting & Governance Checks** | Both | Both | Authored and aligned `rendus/Week1.docx`, `rendus/Week2.docx`, and `rendus/Week3.docx` with executed notebook metrics; maintained `ai_governance/PROMPT_LOG.md` and `ai_governance/AI_AUDIT.md` covering leakage boundaries, panel alignment, correlation pruning, outlier scaling, causal temporal features, and threshold calibration. |

## Verification Protocol

- Every pipeline change in `notebooks/ProjectML.ipynb` is cross-checked by both team members before updating deliverables.
- All reported counts and validation metrics are verified directly from full notebook execution against `data/financial_distress.csv`.
