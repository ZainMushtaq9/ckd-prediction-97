# CKD Prediction — Chronic Kidney Disease (97% accuracy claim)

Repo 09 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and honest validation of the 97% claim on a tiny test set.

Training and results follow the source baseline (same cleaning pipeline, same
7 selected features, same 80/20 split, same 4 models and bagging sweep). Only
the variable names were renamed consistently throughout the notebook, 30 EDA
cells (EDA 1–30) were added, and validation cells (CV, ROC, seed sensitivity,
feature importance, learning curve) were added. No new models were added and
nothing in the training pipeline was changed, except three compatibility fixes
(seaborn heatmap instead of uninstalled `dython`; `ffill()` instead of the
removed `fillna(method=...)`; `estimator=` instead of the removed
`base_estimator=`), and adding `random_state=42` to the source's unseeded
split so the numbers are reproducible at all.

- **Source notebook:** https://www.kaggle.com/code/alextan3344/ckd-prediction-97-accuracy
- **Source author:** Alex Tan3344 (`alextan3344`) — published 2023-02-24 — License: Apache 2.0
- **Dataset:** Chronic Kidney Disease (Kaggle `mansoordaku/ckdisease`, UCI CKD) — 400 rows, 25 columns, target `classification` (ckd 250 / notckd 150)
- **Notebook:** `ckd-prediction-97.ipynb` (61 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, test set n=63, seed 42)

The downloaded source file has no stored outputs, so the "97%" is the Kaggle
page title only — there is no claimed number in the file to compare against.
These numbers were produced by re-running the code.

| Model | Accuracy | Precision (macro / CKD) | Recall (macro / CKD) | F1 (macro / CKD) | ROC-AUC |
|---|---|---|---|---|---|
| k-NN (k=3) | 0.9048 | 0.9091 / 1.0000 | 0.9167 / 0.8333 | 0.9045 / 0.9091 | 0.9552 |
| Logistic Regression | **0.9683** | 0.9655 / 1.0000 | 0.9722 / 0.9444 | 0.9679 / 0.9714 | 0.9650 |
| Decision Tree | **0.9683** | 0.9655 / 1.0000 | 0.9722 / 0.9444 | 0.9679 / 0.9714 | 0.9722 |
| Bagging (100 trees) | **0.9683** | 0.9655 / 1.0000 | 0.9722 / 0.9444 | 0.9679 / 0.9714 | 0.9691 |

5-fold CV accuracy (n=314): k-NN 0.9395, Logistic Regression 0.9682, Decision
Tree 0.9650, Bagging 0.9714. Strongest feature: haemoglobin, then specific
gravity.

**Read the 97% with care:** it is 61/63 patients on one split. Across split
seeds 0–9 the same Logistic Regression scores 0.9365–1.0000, and the source's
outlier step deletes 86 of the 250 CKD patients before training. The CV
scores above are the honest estimate, not any single split.

![Target balance](outputs/figures/eda05_target_balance.png)

![Ranked correlation with CKD](outputs/figures/eda25_feature_target_corr.png)

![Confusion matrices](outputs/figures/confusion_matrices.png)

![ROC curves](outputs/figures/roc_curves.png)

![Seed sensitivity](outputs/figures/seed_sensitivity.png)

## What's inside

- `ckd-prediction-97.ipynb` — clean notebook: 61 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
  source cleaning pipeline, 4 models + bagging sweep, validation (CV, confusion matrices, ROC, seed sensitivity, feature importance, learning curve)
- `data/kidney_disease.csv` — dataset (400 rows)
- `outputs/figures/` — 29 PNG charts
- `outputs/tables/` — 19 CSV tables (model comparison, CV, classification report, seed sensitivity, dataset summary, …)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 09-ckd-prediction-97
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  ckd-prediction-97.ipynb \
  --output ckd-prediction-97.ipynb \
  --ExecutePreprocessor.timeout=900
```

Runs in about 15–20 minutes on this VM and regenerates `outputs/figures/` and
`outputs/tables/`. If the run fails with `Disk quota exceeded`, wait for
parallel downloads to finish and re-run (see `REPORT.md` §9).

## License / attribution

Source notebook by Alex Tan3344, Apache 2.0:
https://www.kaggle.com/code/alextan3344/ckd-prediction-97-accuracy

Dataset: Chronic Kidney Disease, Kaggle `mansoordaku/ckdisease` (UCI CKD).

This reproduction is released under the same Apache 2.0 terms. Please credit
the original author when reusing it. This is a learning notebook, not a medical
diagnosis tool.
