# Chronic Kidney Disease Prediction from Routine Lab Results

Predict chronic kidney disease from 24 routine clinical and lab fields (400 patients, 62.5% CKD) — with missingness kept as signal and repeated cross-validation as the headline, not a single 80-patient test split.

## Results

### Repeated cross-validation — the headline (5-fold × 3 repeats = 15 folds, training data only)

| Model | CV accuracy | CV std | CV ROC-AUC | CV F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9979 | 0.0053 | 1.0000 | 0.9983 |
| Random Forest | 0.9917 | 0.0097 | 0.9999 | 0.9934 |
| XGBoost | 0.9896 | 0.0123 | 0.9993 | 0.9917 |
| kNN (k=5) | 0.9573 | 0.0270 | 0.9916 | 0.9651 |

### Single test split (n = 80) — one draw, not the headline

| Model | Accuracy | Precision | Recall (CKD) | F1 | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| kNN (k=5) | 0.9375 | 1.0000 | 0.9000 | 0.9474 | 0.9973 |
| Logistic Regression | 0.9750 | 1.0000 | 0.9600 | 0.9796 | 0.9673 |

- The test 1.0000 is **never quoted alone**: one patient is 1.25 accuracy points, and the same model scores 0.9875 on two of five different splits (range 0.9875–1.0000).
- Train–test gaps: logistic regression +0.0250, kNN +0.0344, Random Forest 0.0000, XGBoost 0.0000.
- Haemoglobin is the top feature (Random Forest 0.158, XGBoost 0.295), followed by packed cell volume and serum creatinine.
- Final live demo in the notebook: **3/3 CORRECT** on three held-out test patients.

## Data

Classic UCI kidney-disease file `kidney_disease.csv`: 400 patients, 250 CKD / 150 not CKD, 0 exact duplicates. 24 of 25 columns have missing values — and the gaps are signal, not noise: red-blood-cell count missing in 57% of CKD vs 6% of non-CKD patients. Three engineered features (BUN/creatinine ratio, anaemia flag, abnormal-lab count) plus 25 missing-indicator columns give 52 model features. CKD rate by abnormal-lab count: 0.183 at count 1 → 1.000 at counts 3, 4 and 5.

![Lab distributions by target](figures/lab-distributions.png)

![Confusion matrix — XGBoost (one 80-patient split)](figures/confusion-matrix-titled.png)

![XGBoost feature importance (top 10)](figures/feature-importance-xgb.png)

## Files

- `09-ckd-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local CSV, engineers the clinical features and missing indicators, runs repeated CV, checks the split lottery, ablates the indicators, and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: lab distributions, confusion matrix, and feature importance for Random Forest and XGBoost.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Place `kidney_disease.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
