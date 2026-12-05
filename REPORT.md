# Chronic Kidney Disease Prediction from Routine Lab Results

## 1. Title

Chronic Kidney Disease Prediction from Routine Lab Results: Missingness as Signal and Repeated Cross-Validation as the Honest Headline

## 2. Abstract

This project predicts chronic kidney disease (CKD) from 24 routine clinical and lab fields — the classic UCI kidney-disease file: 400 patients, 250 with CKD (62.5%), 150 without. The file is unusually gappy: 24 of 25 columns have missing values, and the gaps are not random — a missing red-blood-cell count appears in 57% of CKD patients but only 6% of non-CKD patients. Three engineered features (BUN/creatinine ratio, an anaemia flag, an abnormal-lab count) and 25 missing-indicator columns are added, giving 52 model features, and four models are compared on a stratified 80/20 split.

On the single 80-patient test split, XGBoost and Random Forest both score **1.0000** accuracy. That number must not be the headline: the test set is 80 patients, one patient is 1.25 points of accuracy, and the same model scores 1.0000, 1.0000, 0.9875, 0.9875 and 1.0000 across five different splits. The honest headline is the repeated cross-validation on the training data only (5-fold × 3 repeats = 15 folds): logistic regression **0.9979 ± 0.0053**, Random Forest 0.9917 ± 0.0097, XGBoost **0.9896 ± 0.0123**, kNN 0.9573 ± 0.0270. Haemoglobin is the single most informative feature (Random Forest importance 0.158, XGBoost 0.295), followed by packed cell volume and serum creatinine — the classic CKD picture.

## 3. Gap

Two habits make most CKD notebooks on this file overstate their result. First, the missing values are treated as a nuisance to be deleted or filled — but the missingness itself carries the diagnosis. A missing haemoglobin, red-cell count or white-cell count is far more common in CKD patients than in healthy ones, because sicker patients have patchier records; deleting those rows deletes the signal. Second, the headline is a single test split of 80 patients. With one patient worth 1.25 accuracy points, a 1.0000 on that split is mostly luck: the same model scores 0.9875 on two of five seeds.

What was missing was a notebook that keeps the missingness as features, and that reports the repeated cross-validation as the headline with the single-split test score shown only as one draw.

## 4. Innovation

- **Missing-indicator features.** One `_was_missing` column is added for each of the 25 columns with gaps (25 indicators), so the model can learn that a missing lab is itself evidence. The indicators are built from the training rows only in spirit — they are simple 0/1 flags of the raw data, so no information crosses the split.
- **Clinical engineered features.** `bun_creatinine_ratio` (BUN over creatinine, a real clinical ratio), `anemia_flag` (haemoglobin below 12) and `abnormal_lab_count` (how many of five labs are out of range). The CKD rate rises from 0.183 at count 1 to 1.000 at counts 3, 4 and 5.
- **Repeated cross-validation as the headline.** 5-fold × 3 repeats (15 folds) on the training data only, reported as mean ± std for every model. The single 80-patient test split is printed with the explicit label "a single draw, not the headline".
- **Split-lottery check.** The best model is refit on five different splits (seeds 0–4) to show the test-accuracy range directly: 0.9875–1.0000, spread 0.0125.
- **Ablation.** XGBoost is refit with and without the missing indicators; on this test split both score ROC-AUC 1.0000, so the indicators are reported as not changing this split's score — the check is run and its null result is stated, not dropped.

## 5. Methodology

1. **Load** the local file `kidney_disease.csv` (400 rows × 26 columns: `id`, 24 clinical/lab fields, `classification`).
2. **Clean:** strip whitespace from string fields, drop the `id` column, convert the 14 numeric columns to numbers. Target: `classification == "ckd"` becomes 1, else 0 (250 CKD / 150 not CKD).
3. **Explore:** descriptive statistics, exact duplicates (0), and missing values per column — plus missingness by target, which shows the gaps are informative, not random.
4. **Engineer** three features: `bun_creatinine_ratio`, `anemia_flag`, `abnormal_lab_count`; then add one `_was_missing` indicator per column with gaps (25 indicators). Total model features: 52.
5. **Split** stratified 80/20 with `random_state=42`: train 320 patients, test 80 patients (50 CKD). The split happens before any preprocessing is fitted.
6. **Preprocess** inside each pipeline: median imputation + standard scaling for numeric columns, most-frequent imputation + one-hot encoding for categorical columns.
7. **Train** four models: logistic regression, kNN (k=5), Random Forest (300 trees) and XGBoost (200 trees, depth 3, learning rate 0.05).
8. **Validate** with RepeatedStratifiedKFold (5 splits × 3 repeats) on the training data only, scoring accuracy, ROC-AUC and F1.
9. **Check the split lottery:** refit the best model on five different splits (seeds 0–4) and report the accuracy range.
10. **Ablate** the missing indicators: refit XGBoost with and without them and compare test ROC-AUC.
11. **Evaluate** on the 80-patient test set: accuracy, precision, recall, F1, ROC-AUC, average precision, classification report, confusion matrix and feature importance. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are the classic UCI chronic-kidney-disease file (`kidney_disease.csv`, 400 rows, 25 features + target) — factual provenance only; no external notebook or author is referenced here.

| Item | Value |
|---|---|
| Rows | 400 |
| Columns loaded | 26 (`id` + 24 fields + `classification`) |
| Columns modelled | 25 (after dropping `id`) |
| Target | CKD 250 (62.5%), not CKD 150 (37.5%) |
| Exact duplicate rows | 0 |
| Columns with missing values | 24 of 25 |
| Most-missing column | rbc (red blood cells), 152 missing |
| Engineered features | 3 (bun_creatinine_ratio, anemia_flag, abnormal_lab_count) |
| Missing-indicator columns | 25 |
| Total model features | 52 |
| Train patients | 320 |
| Test patients | 80 (50 CKD) |

Missingness is informative: rbc missing in 57% of CKD vs 6% of non-CKD; rc 50% vs 5%; wc 40% vs 5%; pot and sod 33% vs 3%; pcv 27% vs 3%; hemo 18% vs 4%. CKD patients have lower haemoglobin and packed cell volume, and higher creatinine, urea and blood glucose — the classic picture.

![Lab distributions by target (haemoglobin, packed cell volume, creatinine, glucose, urea, age)](figures/lab-distributions.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Repeated cross-validation — the headline (5-fold × 3 repeats = 15 folds, training data only)

| Model | CV accuracy | CV std | CV ROC-AUC | CV F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9979 | 0.0053 | 1.0000 | 0.9983 |
| Random Forest | 0.9917 | 0.0097 | 0.9999 | 0.9934 |
| XGBoost | 0.9896 | 0.0123 | 0.9993 | 0.9917 |
| kNN (k=5) | 0.9573 | 0.0270 | 0.9916 | 0.9651 |

### Single test split (n = 80) — one draw, not the headline

| Model | Accuracy | Precision | Recall (CKD) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| XGBoost | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| kNN (k=5) | 0.9375 | 1.0000 | 0.9000 | 0.9474 | 0.9973 | 0.9980 |
| Logistic Regression | 0.9750 | 1.0000 | 0.9600 | 0.9796 | 0.9673 | 0.9868 |

Best model on this split's ROC-AUC: **XGBoost** (headline: repeated CV 0.9896 ± 0.0123).

### Classification report — XGBoost, test set (n = 80)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (not CKD) | 1.0000 | 1.0000 | 1.0000 | 30 |
| 1 (CKD) | 1.0000 | 1.0000 | 1.0000 | 50 |
| **Accuracy** | | | **1.0000** | **80** |
| Macro avg | 1.0000 | 1.0000 | 1.0000 | 80 |
| Weighted avg | 1.0000 | 1.0000 | 1.0000 | 80 |

![Confusion matrix — XGBoost (one 80-patient split)](figures/confusion-matrix.png)

![Confusion matrix — XGBoost (titled)](figures/confusion-matrix-titled.png)

### Feature importance (top 10)

Random Forest: hemo 0.158, pcv 0.113, rc 0.083, sc 0.079, abnormal_lab_count 0.074, sg 0.058, al 0.051, rbc_was_missing 0.039, htn_no 0.036, anemia_flag 0.035.

XGBoost: hemo 0.295, pcv 0.131, sg 0.106, dm_no 0.078, sc 0.060, al 0.058, rc 0.049, htn_no 0.042, pc_was_missing 0.034, hemo_was_missing 0.026.

![Random Forest feature importance (top 10)](figures/feature-importance-rf.png)

![XGBoost feature importance (top 10)](figures/feature-importance-xgb.png)

## 8. Validation

- **Cross-validation:** repeated 5-fold × 3 repeats on the 320 training patients only. Logistic regression leads (0.9979 ± 0.0053), ahead of Random Forest (0.9917 ± 0.0097) and XGBoost (0.9896 ± 0.0123). The CV standard deviations are small, so the models are stable across folds — but the CV table, not the single test split, is the estimate to quote.
- **Train/test gap:** logistic regression train 1.0000 vs test 0.9750 (gap +0.0250); kNN +0.0344; Random Forest 0.0000; XGBoost 0.0000. The gaps are small; the trees fit the training data perfectly (train 1.0) and the test set agrees.
- **Split lottery:** the best model (XGBoost) refit on five splits (seeds 0–4) scores test accuracy 1.0000, 1.0000, 0.9875, 0.9875, 1.0000 — range 0.9875–1.0000, spread 0.0125. One patient is 1.25 points of accuracy here, so any single-split headline between 0.94 and 1.00 is mostly luck.
- **Overfit / underfit verdict:** neither, with a caveat. Train, CV and test agree within 0.035 for every model, so there is no train–test divergence to call overfitting. The caveat is the sample size: 400 patients and an 80-patient test set cannot support a strong generalisation claim, and the perfect test score is a property of this small, clean file, not proof the model would hold on a new clinic's patients.
- **Missing-indicator ablation:** XGBoost with indicators test ROC-AUC 1.0000; without indicators test ROC-AUC 1.0000. On this split the indicators change nothing — the labs themselves already separate the classes — but they are kept because the missingness pattern is real signal in the data, not noise.
- **Data quality:** 0 exact duplicate rows; missing values are extensive (24 columns) and are handled by median/most-frequent imputation inside the pipelines plus the indicator columns — no rows are deleted.

## 9. Final prediction demo

The last notebook cell runs the best model (XGBoost) live on three held-out test rows — the first CKD patient and the first two non-CKD patients in test order:

| Test row | Predicted | P(CKD) | True | Verdict |
|---|---|---|---|---|
| #1 | CKD (1) | 0.998 | CKD (1) | CORRECT |
| #0 | not CKD (0) | 0.003 | not CKD (0) | CORRECT |
| #3 | not CKD (0) | 0.002 | not CKD (0) | CORRECT |

**Correct: 3 / 3.**

## 10. Future plan

1. **More patients:** 400 rows is the binding limit — collect or merge a larger cohort so the test set stops being an 80-patient lottery.
2. **External validation:** test the same pipeline on a second clinic's patients to check whether the missingness pattern and the lab thresholds travel.
3. **Calibration:** check predicted probabilities against observed CKD rates per risk band before any screening use.
4. **Missingness study:** test whether the missing-indicator columns help on a larger sample, where the ablation may actually separate the models.
5. **Simpler model:** logistic regression leads the CV table (0.9979 ± 0.0053) — compare a small, interpretable logistic model against the trees on new data and prefer it if it holds.
6. **Thresholds:** report operating points for screening (high recall) rather than a single 0.5 cut.

## 11. References

- UCI Chronic Kidney Disease file (`kidney_disease.csv`, 400 patients, 24 clinical/lab fields, target `classification`). (Data provenance; the file used here is shipped as a local CSV alongside the notebook.)
- Scikit-learn — LogisticRegression, KNeighborsClassifier, RandomForestClassifier, RepeatedStratifiedKFold, cross-validation, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `09-ckd-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv`.
- **Files needed in the same folder:** `kidney_disease.csv` (400 rows, 26 columns). The notebook loads local files only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the split, the repeated CV, the models and the split-lottery check, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=42`. Train 320 patients, test 80 patients (50 CKD).
- **Expected outputs:** repeated-CV accuracy logistic regression 0.9979 ± 0.0053, XGBoost 0.9896 ± 0.0123; single-split test accuracy XGBoost 1.0000 and Random Forest 1.0000 (n=80 — quote the CV numbers, not the test 1.0); split-lottery range 0.9875–1.0000; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
