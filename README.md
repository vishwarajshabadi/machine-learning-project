# Corporate Financial Distress Forecasting

Dan Cohen-Scali  
Vishwaraj Shabadi

## Overview

One-step-ahead forecasting (`t -> t+1`) of corporate `Financial Distress` on `data/financial_distress.csv` (`shebrahimi/financial-distress`), paired with early-warning evaluation at the `-0.50` distress threshold.

## Repository Structure

- `data/financial_distress.csv`: Raw panel dataset (`3,672` rows, `86` columns, `422` companies, `Time` 1–14).
- `notebooks/ProjectML.ipynb`: End-to-end Week 2 pipeline (data audit, within-company `t -> t+1` alignment, chronological splits, train-only correlation pruning, persistence and Ridge baselines).
- `rendus/Week1.docx`: Week 1 deliverable (problem definition, dataset selection, work plan).
- `rendus/Week2.docx`: Week 2 deliverable (data preparation, splits, baseline evaluation).
- `CONTRIBUTIONS.md`: Module ownership and task breakdown.
- `ai_governance/PROMPT_LOG.md`: Methodological design and specification log.
- `ai_governance/AI_AUDIT.md`: Methodological audit of pipeline checks and fixes.

## Running the Notebook

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/ProjectML.ipynb
```
