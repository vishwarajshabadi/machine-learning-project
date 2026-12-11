# Corporate Financial Distress Forecasting

Dan Cohen-Scali  
Vishwaraj Shabadi

## Overview

One-step-ahead forecasting (`t -> t+1`) of corporate `Financial Distress` on `data/financial_distress.csv` (`shebrahimi/financial-distress`), paired with early-warning evaluation at the `-0.50` distress threshold.

## Repository Structure

- `data/financial_distress.csv`: Raw panel dataset (`3,672` rows, `86` columns, `422` companies, `Time` 1–14).
- `data/financial_distress_clean_panel.csv`: Cleaned `(t -> t+1)` panel dataset (`3,250` transitions).
- `notebooks/ProjectML.ipynb`: End-to-end unified pipeline (data audit, within-company `t -> t+1` alignment, chronological splits, baselines, temporal features, Random Forest, XGBoost, GRU, walk-forward backtest, alert-threshold calibration, and Week 4 macro-drift, bootstrap CI, and unseen-firm diagnostics).
- `rendus/Week1.docx`: Week 1 deliverable (problem definition, dataset selection, work plan).
- `rendus/Week2.docx`: Week 2 deliverable (data preparation, splits, baseline evaluation).
- `rendus/Week3.docx`: Week 3 deliverable (modeling, walk-forward backtest, threshold calibration).
- `report/Report_CohenScali_Shabadi.pdf` (and `.tex` source): Final LaTeX scientific report.
- `report/Presentation_ML_Project_v3.pptx`: Final oral defense slides.
- `report/figures/`: Generated figures from the notebook (`week2_target.png`, `week3_model_comparison.png`, `week3_threshold.png`, `week4_drift_and_ci.png`).
- `ai_governance/CONTRIBUTIONS.md`: 4-module ownership matrix (2 modules per team member).
- `ai_governance/PROMPT_LOG.md`: High-stakes constrained LLM prompts (Weeks 1–3) and Week 4 AI-assisted scope disclosure.
- `ai_governance/AI_AUDIT.md`: Methodological audit of 9 substantive pipeline flaws caught and fixed.

## Running the Notebook

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/ProjectML.ipynb
```
