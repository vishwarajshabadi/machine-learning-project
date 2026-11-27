# AI Audit: Flaws Caught in AI Outputs

Project: American Corporate Bankruptcy Prediction
Notebook: `notebooks/ProjectML.ipynb`

This document lists concrete errors found in outputs of the AI assistant (Claude) used as a support tool during the project, how each was detected, and how it was corrected.

---

## Flaw 1: Incorrect feature correlation claim

**Phase:** Week 2, exploratory data analysis (feature correlation)

**What the AI produced:**
When asked about feature correlations, the AI stated that the maximum pairwise correlation between the 18 financial features was 0.825 (X3 vs X17) and that there were no near-duplicate features (no pair above 0.9), suggesting that no feature needed to be removed.

**How it was detected:**
The correlation matrix was recomputed on the cleaned dataset, using named columns and the absolute upper triangle of the matrix:

```python
corr = df[cols_num].corr().abs()
mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
paires = corr.where(mask).stack().sort_values(ascending=False)
```

**Actual result:**

- `net_sales` vs `total_revenue`: correlation = 1.00 (exact duplicate)
- 13 pairs above 0.9 (e.g. `operating_expenses` vs `net_sales` = 0.993, `ebitda` vs `ebit` = 0.974, `total_assets` vs `total_liabilities` = 0.967)

**Impact if not caught:**
A perfectly collinear duplicate feature would have been kept in the model inputs, adding redundant information and potential instability for linear models.

**Fix:**
`total_revenue` was dropped from the working DataFrame (not from the source CSV), reducing the feature set from 18 to 17 variables. The duplication is also consistent with the accounting identity check `net_sales = total_revenue`, which held for 100% of rows.

---

## Flaw 2: Preprocessing steps placed after the train/test split (data pipeline ordering error)

**Phase:** Week 2, data preparation and baseline

**What the AI produced:**
When asked for code for the missing-value check, the correlation analysis and the removal of `total_revenue`, the AI added these cells at the end of the notebook, after the train/validation/test split and after the baseline model had already been trained.

**How it was detected:**
On review of the notebook execution order: the split cell builds `X = df[cols_num]` before the column is dropped, so `X_train`, `X_val` and `X_test` still contained `total_revenue` even though the analysis said it had been removed. Since the notebook is executed top to bottom, dropping the column afterwards had no effect on the sets already created.

**Impact if not caught:**
The reported baseline would have been trained on a feature set inconsistent with the documented preprocessing (18 features instead of 17), making the methodology section of the report incorrect and the pipeline non-reproducible as described.

**Fix:**
The three cells (missing values, correlation, column removal) were moved before the split, and the entire notebook was re-executed from scratch. Verification after the fix:

- `X_train` shape: (63070, **17**), `X_test` shape: (15593, **17**)
- Company overlap between train and test: 0
- Baseline ROC-AUC (validation): 0.703

---

## Flaw 3: Wrong mapping of an anonymized variable

**Phase:** Week 2, data cleaning (zero-value analysis)

**What the AI produced:**
In an answer about a row where X4 equals 0, the AI referred to X4 as `total_receivables`.

**How it was detected:**
By cross-checking against the renaming dictionary defined in the notebook, which maps:

- `X4` → `ebitda`
- `X7` → `total_receivables`

**Impact if not caught:**
The interpretation of the zero values would have been wrong. A zero in `total_receivables` is economically plausible (e.g. a company with no credit sales), whereas a zero in `ebitda` is a much rarer and more suspicious value (only 3 rows in the dataset). Mislabeling the variable could have led to a wrong cleaning decision.

**Fix:**
All further analysis used the named columns from the renaming dictionary (validated by three accounting identity checks, all at 100%) instead of the raw `X1`–`X18` labels, removing any ambiguity about which variable is being discussed.
