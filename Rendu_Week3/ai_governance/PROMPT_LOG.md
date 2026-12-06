# Prompt Log: High-Stakes Interactions with the AI

Project: Corporate Financial Distress Forecasting

This log documents the most important interactions with the AI assistant (Claude). For each one, it shows how we constrained the AI (assumptions, required structure, leakage guardrails), and what we checked before keeping its answer. Prompts were written in French. The original text is quoted as typed, followed by an English translation.

---

## Prompt 1: Questioning the validation scheme (Dan Cohen-Scali)

**Context:** checking that the cross-validation was adapted to panel data, where each company appears in several periods.

**Prompt (original):**
> « t'as fait un groupKfold pour chaque entreprise ou on en avait pas besoin »

**Translation:** "Did you use a GroupKFold by company, or did we not need one?"

**Constraints imposed:** the validation scheme had to match our forecasting question and could not let a model see future periods.

**What we kept:**
- No GroupKFold. Our question is to forecast next year's score for companies that are already being followed, so all splits are chronological.
- A company-level split would mix periods: a model could learn on periods 10–14 and be evaluated on periods 2–5, which would leak future information. This matters especially for the macroeconomic-like variables, which are shared by all companies in a period.
- Generalisation to unseen companies is noted as a possible robustness check for Week 4. It would need a split that is both by company and chronological.

---

## Prompt 2: Questioning an unjustified model (Dan Cohen-Scali)

**Context:** the validation table contained an equal-weight average of Ridge, Random Forest and gradient boosting.

**Prompt (original):**
> « et il y a un probleme avec le avrage de 3 models pourquoi tu fais ça »
>
> « je ne fais pas le lab6 mais le projet »

**Translation:** "And there is a problem with the average of 3 models. Why are you doing that?" / "I am not doing Lab 6 but the project."

**Constraints imposed:** every model in the report must answer the project question. An exercise from another lab is not a justification.

**What we checked:**
- The average was worse than the Random Forest alone (validation MAE 0.895 vs 0.877), because the weaker Ridge model pulled it down.
- It was removed from the notebook and the report, and no other result changed (see AI_AUDIT.md, Flaw 2).

---

## Prompt 3: Leakage verification (Dan Cohen-Scali)

**Context:** while the truncation test was being explained.

**Prompt (original):**
> « quand tu dit supprimer en quoi les information ne restent ils pas en memoire et n'y aurait il pas du data leakage dans ce cas »
>
> « vérifie bien qu'il n'y a plus aucun data leakage »

**Translation:** "When you say 'delete', how does the information not stay in memory, and wouldn't there be data leakage in that case?" / "Check carefully that there is no data leakage left."

**Constraints imposed:**
- every step had to respect the rule "a model that predicts a period may only use earlier periods";
- the verification had to be demonstrated, not just asserted.

**What we checked:**
- The question revealed two leaks: a feature selection made on the whole training set, and hyperparameters reused in the backtest (see AI_AUDIT.md, Flaws 3 and 4). Both were fixed with walk-forward tuning.
- At our request, the AI proposed and ran two perturbation tests on a separate copy of the data, with future periods replaced by random noise.
- Every result that should not depend on the future stayed identical (maximum difference 3.6e-15). As a control, the results that should change did change.

---

## Prompt 4: Checking consistency with the Week 2 deliverable (Dan Cohen-Scali)

**Context:** final check of the Week 3 notebook and report before submission.

**Prompt (original):**
> « est ce que je suis toujours en coherence avec le week 2 ou j'ai oublié quelque chose »

**Translation:** "Am I still consistent with Week 2, or did I forget something?"

**Constraints imposed:** every commitment written in the submitted Week 2 report had to be checked against the Week 3 notebook and report, not just the overall plan.

**What we checked:**
- Every Week 2 commitment is covered: temporal features (changes, rolling mean, x81), Random Forest, XGBoost, GRU, rolling-origin backtest, alert threshold, the separation of x81 for a clean comparison, and the same split, metrics, preprocessing and Ridge grid.
- One point was noted for improvement: Ridge (+temporal) selects alpha = 1000, the edge of the grid inherited from Week 2.
