# Contributions & Module Ownership

Project: Corporate Financial Distress Forecasting (`notebooks/ProjectML.ipynb`)  
Team: Dan Cohen-Scali, Vishwaraj Shabadi

## Module Ownership Matrix

| Module | Primary Owner | Reviewer / Support | Key Deliverables & Responsibilities |
| :--- | :--- | :--- | :--- |
| **1. Data Audit, Panel Alignment & Temporal Splits** | Dan Cohen-Scali | Vishwaraj Shabadi | Loaded `data/financial_distress.csv` (3,672 rows, 86 columns, 422 companies, `Time` 1–14); verified 0 NaNs and 0 exact or `(Company, Time)` duplicates; implemented within-company `t -> t+1` target shifting (`groupby("Company").shift(-1)`) filtered to consecutive transitions (`time_next - Time == 1`, yielding 3,250 transitions and 120 distressed outcomes); implemented chronological train/val/test splits (`Time <= 9`, `10..11`, `>= 12`) with strict ordering checks and train-only `|r| > 0.98` collinearity audit (19 highly collinear pairs identified; all predictors retained under L2/tree regularization, with `x81` separated for Week 3). |
| **2. Preprocessing, Baselines & Evaluation Framework** | Vishwaraj Shabadi | Dan Cohen-Scali | Built the `ColumnTransformer` + `Pipeline` preprocessing (`OneHotEncoder(handle_unknown="ignore")` for 37-category `x80`, training-fitted 1%–99% quantile clipping + `StandardScaler` for numerical inputs); implemented persistence (`y_t`) and Ridge (`alpha in [0.1, 1, 10, 100, 1000]`, selected `alpha=0.1` by validation MAE `0.9557`) baselines; diagnosed heavy-tail outlier sensitivity and built dual continuous (`MAE`, `RMSE`, `MAE distressed`) and `-0.50` early-warning (`PR-AUC`, `Precision`, `Recall`, `F1`) evaluation in `evaluate()`. |
| **3. Advanced Modeling, GRU & Walk-Forward Backtest** | Dan Cohen-Scali | Vishwaraj Shabadi | Engineered causal temporal features (period-over-period changes, rolling means, `x81` separation); implemented and tuned Random Forest, unweighted/weighted XGBoost, and a PyTorch GRU sequence model (3-period company history, justified via Cho et al., 2014 & Chung et al., 2014); ran leak-free walk-forward tuning and backtesting over target periods 6–12 (63 distress events) with future-perturbation leakage tests and alert-threshold calibration. |
| **4. Week 4 Diagnostics, Governance & Scientific Reporting** | Vishwaraj Shabadi | Dan Cohen-Scali | Implemented Week 4 diagnostics in `notebooks/ProjectML.ipynb` (Cells 29–32: macro-drift ablation, 2,000-resample bootstrap 95% CIs, company-disjoint + chronological robustness check, expanded Ridge `alpha` grid); maintained `ai_governance/PROMPT_LOG.md` (6 constrained prompts + Week 4 disclosure: 2 Vishwaraj, 4 Dan) and `ai_governance/AI_AUDIT.md` (9 caught flaws: 5 Vishwaraj, 4 Dan); produced the LaTeX scientific report (`report/Report_CohenScali_Shabadi.pdf`) and aligned `rendus/Week1–3.docx` and `report/Presentation_ML_Project_v3.pptx` with executed notebook outputs. |

## Verification Protocol

- Every pipeline change in `notebooks/ProjectML.ipynb` is cross-checked by both team members before updating deliverables.
- All reported counts, validation metrics, and backtest results are verified directly from full notebook execution against `data/financial_distress.csv`.
