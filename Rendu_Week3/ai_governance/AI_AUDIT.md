# AI Audit: Flaws Caught in AI Outputs

Project: Corporate Financial Distress Forecasting
Notebook: `notebooks/Week3.ipynb`

The AI assistant (Claude) was used as a support tool during Week 3. Every proposal was checked against our rules before being kept: no data leakage, the original CSV never modified, and consistency with our Week 2 deliverable. This document lists four flaws we found in its proposals and how each was corrected.

---

## Flaw 1: Week 2 plan not followed

**What the AI proposed:** to replace XGBoost with `HistGradientBoostingRegressor`, drop the GRU, and calibrate the alert threshold on the validation set instead of a rolling-origin backtest.

**How it was detected:** by comparing the proposal with the "Next steps" section of our Week 2 report, which commits to Random Forest, XGBoost, a GRU, a rolling-origin backtest and the choice of an alert threshold.

**Impact if not caught:** the Week 3 deliverable would have contradicted the submitted Week 2 plan, and the threshold would have been chosen on only 12 distress events.

**Fix:** the plan was kept:
- XGBoost, in an unweighted and a weighted version;
- a GRU reading the last 3 periods of each company;
- a walk-forward backtest over target periods 6–12 (63 distress events) to compare alert systems and choose the thresholds.

---

## Flaw 2: Unjustified averaging ensemble

**What the AI proposed:** to keep an equal-weight `VotingRegressor` of Ridge, Random Forest and gradient boosting as a candidate model.

**How it was detected:** on the validation set, the average was worse than the Random Forest alone (MAE 0.895 vs 0.877), and it answered no question of the project (see PROMPT_LOG.md, Prompt 2).

**Impact if not caught:** a model without justification or added value would have been included in the comparison.

**Fix:** the ensemble was removed. No other result changed.

---

## Flaw 3: Data leakage through feature selection

**What the AI proposed:** to build change features only for the 5 measures most correlated with `y_next` on the whole training set (target periods 2–10).

```python
corr_with_target = train[num_cols].corrwith(train["y_next"]).abs()
top5 = corr_with_target.sort_values(ascending=False).index[:5].tolist()
```

**How it was detected:** by reviewing the order of operations. The selection had already seen periods 7–10, the same periods that the time-based tuning folds were supposed to predict without any prior knowledge (see PROMPT_LOG.md, Prompt 3).

**Impact if not caught:** the hyperparameter choice would have used information from the periods being predicted.

**Fix:** no selection step. The change from t−1 to t is computed for all 79 measures, so no choice depends on the target.

---

## Flaw 4: Data leakage through hyperparameters reused in the backtest

**What the AI proposed:** to refit the models at each backtest origin while reusing hyperparameters chosen once: on training folds 7–10, or on the validation set for the Ridge baseline. Some backtest periods had therefore been used to choose the settings that predicted them.

**How it was detected:** by checking every step against the rule "a model that predicts a period may only use earlier periods" (see PROMPT_LOG.md, Prompt 3).

**Impact if not caught:** the backtest used to choose the alert thresholds would have been biased in favour of the tuned models.

**Fix:** walk-forward tuning. To predict target period c, every model is tuned and trained only on target periods < c. This includes the Ridge baseline and the number of GRU epochs.

**Verification:** two perturbation tests were run on a separate copy of the data (the original CSV is not modified). Future periods were replaced by random noise and the notebook was run again:
- With periods 13–14 replaced, all validation and backtest results were identical.
- With periods ≥ 10 replaced, the backtest predictions for periods 6–10 were identical.
- As a control, the predictions that should change did change.
