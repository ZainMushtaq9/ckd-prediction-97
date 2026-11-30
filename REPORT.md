# CKD Prediction — Chronic Kidney Disease (97% accuracy claim)

## Complete Report — Repo 09 of the GitHub 200-Notebooks Project

**Notebook:** `ckd-prediction-97.ipynb` (61 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**What changed in this rebuild (29 November 2026):**
training and results follow the source baseline — same cleaning pipeline, same
7 selected features, same 80/20 split ratio, same 4 models (k-NN k=3, Logistic
Regression, Decision Tree, Bagging with 100 trees) and the same bagging
n_estimators sweep. Only the variable names were renamed consistently
throughout the notebook, 30 EDA cells (EDA 1–30) were added, and validation
cells (5-fold CV, ROC curves, seed sensitivity, feature importance, learning
curve) were added. No new models were added and nothing in the training
pipeline was changed, except the compatibility fixes listed in Section 1.

**Small-sample warning — read this first.** The claimed 97% comes from a
single test split of **63 patients**. One patient is ~1.6 points of accuracy,
and re-splitting the same data with a different seed moves Logistic Regression
accuracy anywhere from 0.9365 to 1.0000 (Section 6.6). The honest estimate is
the 5-fold cross-validation accuracy (Section 6.1), not any single split.
On top of that, the source cleaning pipeline deletes 86 of the 250 CKD
patients as "outliers" (Section 2) — the 97% is measured on data from which
the hardest third of the CKD class was removed.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/alextan3344/ckd-prediction-97-accuracy |
| Source file (audit only, not in this folder) | `../_source-archive/09-ckd-prediction-97/ckd-prediction-97-accuracy.ipynb` (25 KB, as downloaded via `kaggle kernels pull`) |
| Author | Alex Tan3344 (Kaggle username `alextan3344`) |
| Published | 2023-02-24 (last run 2023-02-24 20:27 UTC; 11 votes, 1,230 views) |
| License | Apache 2.0 |
| Dataset used by the source | Chronic Kidney Disease — Kaggle input `ckdisease/kidney_disease.csv` |
| Models in the source | k-NN (k=3), Logistic Regression, Decision Tree, Bagging (100 trees), plus a Bagging n_estimators sweep (2–16) |

**Attribution:** This repo is a reproduction and extension of the Kaggle notebook above.
The original work is by Alex Tan3344, licensed under Apache 2.0. The new notebook,
the 30-cell EDA, the validation tables and this report are new work built on it.
The source notebook is kept unchanged in `_source-archive/09-ckd-prediction-97/` for audit
only; it is not part of this repo folder.

**Important note on the source file:** The downloaded source `.ipynb` contains
**41 code cells, 10 markdown cells and 0 stored outputs** (all execution counts
are empty). That means **no accuracy or other result can be read from the file
itself** — there is no 97% written in the file to copy. The "97%" exists only
in the Kaggle page title ("CKD Prediction (97% accuracy)"). Section 5 therefore
lists the source claim as "page title only, not recorded in the file" and
compares it with the numbers produced by re-running the code. Nothing in this
report is copied from a claim that does not exist in the file.

What the source code does (by cell number in the downloaded file):

- **Cells 1–2:** `!pip install dython` (for correlation plotting); imports (pandas, numpy, matplotlib, seaborn, dython, scipy, sklearn).
- **Cell 3:** loads `/kaggle/input/ckdisease/kidney_disease.csv`, prints shape/info/columns.
- **Cells 4–7:** `head()`, drops `id`, prints dtypes, prints unique values per column.
- **Cells 8–10:** strips tab characters from 6 columns, fixes `" yes"` in `dm`, replaces `"?"` with the column mean, forward-fills (limit 1), then fills remaining NaNs with each column's mode.
- **Cells 11–14:** null check, categorical-column list, LabelEncoder on 11 categorical columns, `pcv`/`wc`/`rc` cast to float, dtypes check.
- **Cells 16–17:** group means by `classification`; dython `associations()` correlation heatmap.
- **Cell 18:** z-score outlier removal (`|z| < 3` on every numeric column).
- **Cells 19–29:** bar/box/violin plots of `rbc`, `pc`, `sod`, `al`, `sg`, `su`/`pcv`, `hemo`/`ane`, `pc`/`wc`, `sg`/`rc`, `htn`, `dm` by classification.
- **Cells 31–32:** feature selection — drops 17 columns, leaving 7 features + target; prints columns/shape.
- **Cells 34–35:** `train_test_split(X, y, test_size=0.20)` — **no `random_state`, no stratification**.
- **Cells 37–39:** helper functions `prediction_plot` (accuracy, MAE, MSE, RMSE, classification report) and `conf` (confusion-matrix plot).
- **Cells 41–47:** k-NN (k=3), Logistic Regression (`random_state=0, max_iter=1000`), Decision Tree (`random_state=0`), Bagging (`DecisionTreeClassifier`, 100 trees, `random_state=8`).
- **Cells 48–49:** Bagging sweep over `n_estimators = [2, 4, 6, 8, 10, 12, 14, 16]` and a score plot.

### Compatibility fixes (the only changes to the pipeline)

| Source code | Problem in this environment | Fix in this notebook |
|---|---|---|
| `!pip install dython` + `from dython.nominal import associations` | `dython` is not installed in `venv_nb`, and no install was done for this task | The correlation heatmap is drawn with seaborn on the same cleaned numeric data (`correlation_heatmap_cleaned.png`); the information is identical |
| `df.fillna(method="ffill", limit=1)` | `fillna(method=...)` was removed in pandas 3.x (`TypeError`, verified) | `df.ffill(limit=1)` — same operation |
| `BaggingClassifier(base_estimator=...)` | `base_estimator` was removed in scikit-learn 1.x | `BaggingClassifier(estimator=...)` — same parameter, renamed |
| `train_test_split(X, y, test_size=0.20)` with no seed | Unseeded split: every run gives a different test set and a different accuracy, so nothing is reproducible or verifiable | `random_state=42` added, **no stratification added** (the source did not stratify). This is the one reproducibility fix; it is what makes the numbers below checkable at all |

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Chronic Kidney Disease (UCI CKD dataset, 400 patients) |
| Source used for this reproduction | Kaggle dataset `mansoordaku/ckdisease` — the exact input slug the source notebook uses (`/kaggle/input/ckdisease/kidney_disease.csv`); downloaded with `kaggle datasets download -d mansoordaku/ckdisease` |
| Local copy in this repo | `data/kidney_disease.csv` (400 rows, 48 KB) |
| Rows | **400** |
| Columns | **26** — `id`, `age`, `bp`, `sg`, `al`, `su`, `rbc`, `pc`, `pcc`, `ba`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`, **`classification`** (target) |
| Target | `classification`: `ckd` vs `notckd` |
| Target distribution (raw file) | `ckd` 248 + `ckd\t` 2 (tab typo) = **250 (62.5%)**; `notckd` **150 (37.5%)** |
| Duplicated rows | 0 |
| Train / test split | 80/20, seed 42, **not stratified** → train **251** (128 ckd, 123 notckd), test **63** (36 ckd, 27 notckd) |
| Features used for training | **7** — `sg`, `al`, `hemo`, `pcv`, `rc`, `htn`, `dm` (source feature selection; 17 columns dropped) |

### Dirty data in the raw file

The file is messier than it looks: tabs are embedded inside cells (`\tno`, `\tyes`,
`\t43`, `ckd\t`), `" yes"` has a leading space in `dm`, and exactly **3 cells
contain `\t?`** (one each in `rc`, `pcv`, `wc`). The source pipeline handles
all of this only because of its order: tab-strip first (turning `\t?` into
`?`), then `?` → column mean. If the steps ran in the other order the `?`
cells would be missed.

### Missing values

| Column | Missing (count) | Missing (%) |
|---|---|---|
| rbc | 152 | 38.0% |
| rc | 130 | 32.5% |
| wc | 105 | 26.2% |
| pot | 88 | 22.0% |
| sod | 87 | 21.8% |
| pcv | 70 | 17.5% |
| pc | 65 | 16.2% |
| hemo | 52 | 13.0% |
| su | 49 | 12.2% |
| sg | 47 | 11.8% |
| al | 46 | 11.5% |
| bgr | 44 | 11.0% |
| bu | 19 | 4.8% |
| sc | 17 | 4.2% |
| bp | 12 | 3.0% |
| age | 9 | 2.2% |
| pcc, ba | 4 each | 1.0% |
| htn, dm, cad | 2 each | 0.5% |
| appet, pe, ane | 1 each | 0.2% |

Handling (exactly as in the source): forward-fill with limit 1, then fill every
remaining NaN with the column's **mode** (most frequent value). After this,
0 nulls remain. Note the mode fill is crude — e.g. `rbc` is filled with
"normal" for 152 patients, and `rc` with its mode 5.2.

**Missingness is not random — it leaks the target.** Missing values are
concentrated in CKD patients: `rbc` missing in 143 ckd vs 9 notckd patients,
`rc` 123 vs 7, `wc` 98 vs 7, `sod` 82 vs 5, `pot` 83 vs 5, `pcv` 66 vs 4,
`hemo` 46 vs 6 (full table: `outputs/tables/eda30_missing_by_target.csv`).
A model can partly "diagnose" CKD from *which tests were never recorded*.
That is a property of this dataset, not of real clinical practice.

### The outlier step deletes a third of the CKD class

The source removes every row with `|z| >= 3` on **any** numeric column
(including the label-encoded categorical columns). Result: **400 → 314 rows
(86 removed, 21.5%) — and all 86 removed rows are CKD patients**
(ckd 250 → 164; notckd 150 → 150). CKD patients have extreme lab values
(high `bu`/`sc`/`bgr`, low `hemo`), so the sickest patients look like
"outliers" to a z-score and are thrown away. The models are then trained and
tested on the *easiest* 314 patients. Every accuracy in this report is
measured after that deletion, and the deletion is part of the source baseline,
so it is kept — but it is the single biggest reason the numbers look good.

Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):

| Column | Mean | Std | Min | Median | Max | n |
|---|---|---|---|---|---|---|
| age | 51.48 | 17.17 | 2 | 55 | 90 | 391 |
| bp | 76.47 | 13.68 | 50 | 80 | 180 | 388 |
| sg | 1.0174 | 0.0057 | 1.005 | 1.02 | 1.025 | 353 |
| al | 1.02 | 1.35 | 0 | 0 | 5 | 354 |
| bgr | 148.04 | 79.28 | 22 | 121 | 490 | 356 |
| bu | 57.43 | 50.50 | 1.5 | 42 | 391 | 381 |
| sc | 3.07 | 5.74 | 0.4 | 1.3 | 76 | 383 |
| sod | 137.53 | 10.41 | 4.5 | 138 | 163 | 313 |
| pot | 4.63 | 3.19 | 2.5 | 4.4 | 47 | 312 |
| hemo | 12.53 | 2.91 | 3.1 | 12.65 | 17.8 | 348 |

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). All EDA
cells work on a copy of the raw data (`eda_df`), so they cannot change the
training data or the results. (`pcv`/`wc`/`rc` are coerced to numeric inside
the EDA cells only, on the copy.)

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 400 rows × 26 columns; 11 numeric, rest strings |
| 2 | First 10 rows | `head(10)` | Real records; empty cells and tab-prefixed values visible immediately |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean age ≈ 51, mean hemo ≈ 12.5, `bgr` max 490, `sc` max 76 |
| 5 | Target balance | Counts, % and bar chart | ckd 250 (62.5%) vs notckd 150 (37.5%), after fixing the `ckd\t` typo |
| 6 | Missing values | Literal NaNs per column | `rbc` 152 (38.0%), `rc` 130 (32.5%), `wc` 105 (26.2%); no column is complete except `id` and the target |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 duplicates; `dm` has 5 raw spellings (`no`, `yes`, ` yes`, `\tno`, `\tyes`) |
| 8 | Histograms of all numeric features | 14 histograms | `bgr`, `bu`, `sc` strongly right-skewed; `sg`/`al`/`su` are near-discrete |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + boxplots | Most IQR outliers in `su` (61), `sc` (51), `bu` (38), `bp` (36), `bgr` (34) |
| 10 | Correlation matrix (numbers) | Full correlation table | `hemo`–`pcv` 0.89; `al`–`su` 0.63; most other pairs weak |
| 11 | Correlation heatmap | Heatmap of the same matrix | `hemo`/`pcv` block is the darkest off-diagonal pair |
| 12 | Age distribution by target | Histograms by target | ckd mean age 54.5 (median 59) vs notckd 46.5 (median 46) |
| 13 | Haemoglobin by target | Histograms by target | ckd mean hemo 10.6 vs notckd 15.2 — barely overlapping |
| 14 | Packed cell volume by target | Histograms by target | ckd mean pcv 32.9 vs notckd 46.3 |
| 15 | Age vs blood pressure by target | Scatter, coloured by target | Older + higher-bp points more often ckd; no clean line |
| 16 | Haemoglobin vs pcv by target | Scatter, coloured by target | Low hemo + low pcv is almost always ckd |
| 17 | Boxplot — haemoglobin by target | Boxplot | Boxes barely overlap — hemo is the best single feature |
| 18 | Boxplot — age by target | Boxplot | ckd box sits higher but overlaps a lot |
| 19 | Group means by target | Mean per feature, both groups | Biggest gaps: `bgr` +67.7, `bu` +39.6, `hemo` −4.54, `pcv` −13.40, `al` +1.72, `sc` +3.55; `al`/`su` mean exactly 0.0 for notckd |
| 20 | Pair relationships | Pair plot (age, bp, bgr, hemo) | `hemo` separates the groups best; other features help only in combination |
| 21 | Red blood cells by target | Crosstab + bar chart | `rbc` abnormal: almost all ckd; normal: mixed |
| 22 | Pus cell / pus cell clumps by target | Crosstabs + bar charts | `pc` abnormal and `pcc` present skew heavily to ckd |
| 23 | Hypertension / diabetes / CAD by target | Crosstabs + bar charts | `htn` yes, `dm` yes and `cad` yes are all more common in ckd |
| 24 | Appetite / pedal edema / anaemia / bacteria by target | Crosstabs + bar charts | Poor appetite, edema and anaemia all skew to ckd |
| 25 | Correlation of every numeric feature with CKD, ranked | Ranked table + bar chart | hemo −0.769, pcv −0.741, sg −0.732, rc −0.699, al +0.627, bgr +0.420, bu +0.381, su +0.344, sc +0.300, bp +0.294 |
| 26 | Age bands vs CKD rate | Bands + rate table and chart | 31–40: 0.375 (n=40); 41–50: 0.544; 51–60: 0.652; 61–70: 0.802 (n=86); 71+: 0.739 |
| 27 | Haemoglobin bins vs CKD rate | Bins + rate table and chart | hemo ≤12: **1.000** (n=153); 12–14: 0.533; 14–16: 0.127; >16: 0.024 — hemo alone nearly decides it |
| 28 | Albumin levels vs CKD rate | Levels + rate table and chart | al = 0: 0.271 (n=199); al ≥ 1: **1.000** (n=155) — every patient with any albumin is ckd |
| 29 | Specific gravity vs CKD rate | Levels + rate table and chart | sg ≤ 1.015: **1.000** (n=166); sg 1.02: 0.292; sg 1.025: 0.136 |
| 30 | Missingness, split by target | Missing counts per column, by target | Missingness is concentrated in ckd (e.g. `rbc` 143 vs 9) — see Section 2 |

**Correction to EDA 6 as stored in the notebook:** the notebook's EDA 6 table
reports 0 `"?"` cells, because its check (`dtype == object`) does not match
pandas 3.x string columns and the raw values are `"\t?"`, not `"?"`. The raw
file in fact contains exactly **3** such cells (one each in `rc`, `pcv`, `wc`),
verified by reading the file as text. The cleaning pipeline itself handles
them correctly (tab-strip first, then `?` → mean), so no result is affected;
only that one EDA table column understates the count. It is recorded here
rather than silently left.

**Main EDA conclusions:** this dataset is nearly separable on routine lab
values. Haemoglobin ≤ 12 means CKD in 153/153 patients; any albumin (al ≥ 1)
means CKD in 155/155; specific gravity ≤ 1.015 means CKD in 166/166. The
models in Section 4 are mostly rediscovering those three thresholds, which is
why the accuracy is so high — and why it should not be read as "the model
learned subtle medicine". The CKD class is older (mean 54.5 vs 46.5) with far
worse kidney labs (`bgr` 175 vs 108, `bu` 72 vs 33, `sc` 4.41 vs 0.87).

---

## 4. Models

All models use the source preprocessing (Section 2: mode imputation, label
encoding, z-score outlier removal, 7 selected features). **No scaling** is
applied anywhere — the source does not scale, so k-NN runs on raw units
(`wc` in the thousands vs `sg` ≈ 1.01).

| Model | Settings (base) | Features |
|---|---|---|
| k-NN | `n_neighbors=3` | 7 selected, unscaled |
| Logistic Regression | `random_state=0, max_iter=1000` | 7 selected, unscaled |
| Decision Tree | `random_state=0` (default depth) | 7 selected, unscaled |
| Bagging | `DecisionTreeClassifier`, `n_estimators=100`, `random_state=8` | 7 selected, unscaled |

### Tuning — Bagging n_estimators (test accuracy, n=63)

| n_estimators | Test accuracy |
|---|---|
| 2 | 0.9683 |
| 4 | **0.9683** |
| 6 | 0.9524 |
| 8 | 0.9524 |
| 10 | 0.9524 |
| 12 | 0.9524 |
| 14 | 0.9524 |
| 16 | 0.9524 |

Full table: `outputs/tables/tuning_results.csv`. Tuning does nothing here:
2 trees already reach the best score and more trees only lose one patient
(0.9683 → 0.9524 is a single test patient). There is no meaningful
hyperparameter signal at n=63.

---

## 5. Results — claimed vs reproduced accuracy

**Read this table carefully.** The source file has no stored outputs, so there
is **no source-claimed accuracy in the file** to compare against. The "97%"
is the Kaggle page title only. The "Reproduced" column is what this project
actually measured by running the code (test set n=63, seed 42). Precision /
recall / F1 are reported two ways: macro-averaged, and for the CKD class
itself (class 0 — the patients who actually have the disease).

| Model | Claimed accuracy (source) | Reproduced accuracy (this run) | Precision (macro / CKD) | Recall (macro / CKD) | F1 (macro / CKD) | ROC-AUC |
|---|---|---|---|---|---|---|
| k-NN (k=3) | 97% — page title only, not in the file | **0.9048** (57/63) | 0.9091 / 1.0000 | 0.9167 / 0.8333 | 0.9045 / 0.9091 | 0.9552 |
| Logistic Regression | 97% — page title only, not in the file | **0.9683** (61/63) | 0.9655 / 1.0000 | 0.9722 / 0.9444 | 0.9679 / 0.9714 | 0.9650 |
| Decision Tree | 97% — page title only, not in the file | **0.9683** (61/63) | 0.9655 / 1.0000 | 0.9722 / 0.9444 | 0.9679 / 0.9714 | 0.9722 |
| Bagging (100 trees) | 97% — page title only, not in the file | **0.9683** (61/63) | 0.9655 / 1.0000 | 0.9722 / 0.9444 | 0.9679 / 0.9714 | 0.9691 |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** at seed 42, three of the four models reproduce the
title's 97% almost exactly (0.9683 = 61/63, i.e. 96.8% rounded up). k-NN is
clearly worse (0.9048) — unsurprising with no feature scaling. But the
agreement is a property of this one lucky split, not of the models: Section
6.6 shows the same Logistic Regression scoring anywhere from 0.9365 to 1.0000
depending on the split seed, including a perfect 1.0000 at seed 8. The 97% is
real for this split and fragile as a claim about the model.

**Best test accuracy (tied, 0.9683):** Logistic Regression, Decision Tree, Bagging.
**Best ROC-AUC (0.9722):** Decision Tree.
**Best F1 macro (0.9679):** Logistic Regression, Decision Tree, Bagging (tied).

---

## 6. Model validation

### 6.1 5-fold cross-validation (cleaned data, n=314)

StratifiedKFold, 5 splits, shuffle, seed 42. Full table: `outputs/tables/cv_table.csv`.

| Model | CV accuracy mean ± std | CV accuracy scores | CV F1 (macro) mean ± std |
|---|---|---|---|
| k-NN (k=3) | 0.9395 ± 0.0119 | 0.9206, 0.9365, 0.9524, 0.9524, 0.9355 | 0.9394 ± 0.0119 |
| Logistic Regression | 0.9682 ± 0.0174 | 0.9524, 0.9524, 1.0000, 0.9683, 0.9677 | 0.9681 ± 0.0174 |
| Decision Tree | 0.9650 ± 0.0155 | 0.9365, 0.9841, 0.9683, 0.9683, 0.9677 | 0.9649 ± 0.0156 |
| Bagging (100 trees) | **0.9714 ± 0.0211** | 0.9365, 0.9841, 0.9683, 0.9683, 1.0000 | **0.9714 ± 0.0211** |

**Reading:** CV agrees with the single test split (0.94–0.97), which is
reassuring, but the fold-to-fold spread is wide — Bagging's folds run from
0.9365 to 1.0000. With 314 patients a fold holds only ~63 patients, so a
single fold's score moves by ~1.6 points per patient. CV is the honest
estimate and it is still high, because the classes are nearly separable
(Section 3).

### 6.2 Confusion matrices (test set, n=63; rows = true, columns = predicted; 0 = ckd, 1 = notckd)

| Model | [[TN, FP], [FN, TP]] |
|---|---|
| k-NN (k=3) | [[30, 6], [0, 27]] |
| Logistic Regression | [[34, 2], [0, 27]] |
| Decision Tree | [[34, 2], [0, 27]] |
| Bagging (100 trees) | [[34, 2], [0, 27]] |

Chart: `outputs/figures/confusion_matrices.png`.
Every model catches **all 27 notckd patients** (zero false negatives for the
notckd class) and misses **2 ckd patients** (except k-NN, which misses 6).
In disease terms: CKD recall is 0.9444 (34/36) for the three good models and
0.8333 (30/36) for k-NN; CKD precision is 1.0000 everywhere — no healthy
patient is ever called CKD in this test set.

### 6.3 ROC-AUC

| Model | ROC-AUC |
|---|---|
| k-NN (k=3) | 0.9552 |
| Logistic Regression | 0.9650 |
| Decision Tree | **0.9722** |
| Bagging (100 trees) | 0.9691 |

Chart: `outputs/figures/roc_curves.png`. All models are far above chance
(0.5) and close to each other; no model dominates the ROC curve.

### 6.4 Classification report (test set)

Full table: `outputs/tables/classification_report.csv`.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| k-NN (k=3) | ckd | 1.0000 | 0.8333 | 0.9091 | 36 |
| k-NN (k=3) | notckd | 0.8182 | 1.0000 | 0.9000 | 27 |
| Logistic Regression | ckd | 1.0000 | 0.9444 | 0.9714 | 36 |
| Logistic Regression | notckd | 0.9310 | 1.0000 | 0.9643 | 27 |
| Decision Tree | ckd | 1.0000 | 0.9444 | 0.9714 | 36 |
| Decision Tree | notckd | 0.9310 | 1.0000 | 0.9643 | 27 |
| Bagging (100 trees) | ckd | 1.0000 | 0.9444 | 0.9714 | 36 |
| Bagging (100 trees) | notckd | 0.9310 | 1.0000 | 0.9643 | 27 |

### 6.5 Feature importance (Decision Tree; added validation, not a new model)

Full table: `outputs/tables/feature_importance.csv`. Tree depth 5, 6 leaves.

| Feature | Importance |
|---|---|
| hemo | **0.7140** |
| sg | 0.1948 |
| htn | 0.0598 |
| dm | 0.0158 |
| pcv | 0.0156 |
| al | 0.0000 |
| rc | 0.0000 |

Chart: `outputs/figures/feature_importance.png`. The tree leans almost
entirely on haemoglobin (0.714) and specific gravity (0.195) — the same two
thresholds the EDA found. `al` gets 0.0000 importance here even though
al ≥ 1 perfectly predicts CKD in the raw data, because `hemo`/`sg` already
split those patients first; importance measures what *this* tree used, not
what is predictive in general.

### 6.6 Seed sensitivity — the fragility test (the key validation)

Same pipeline, same models, only `train_test_split`'s `random_state` changed
(seeds 0–9; test n=63 each time). Full table: `outputs/tables/seed_sensitivity.csv`.

| Model | Accuracy range (seeds 0–9) | Mean | Worst seed | Best seed |
|---|---|---|---|---|
| k-NN (k=3) | 0.9048 – 0.9524 | 0.9270 | 0.9048 (seeds 6, 8) | 0.9524 (seed 9) |
| Logistic Regression | 0.9365 – **1.0000** | 0.9619 | 0.9365 (seeds 1, 7) | 1.0000 (seed 8) |
| Decision Tree | 0.9365 – 0.9841 | 0.9635 | 0.9365 (seeds 4, 9) | 0.9841 (seeds 1, 6) |
| Bagging (100 trees) | 0.9365 – 0.9841 | 0.9730 | 0.9365 (seed 9) | 0.9841 (seeds 0, 1, 2, 4, 6, 8) |

Chart: `outputs/figures/seed_sensitivity.png`.
**This is the honest version of the headline.** The source's split was
unseeded, so the "97%" it printed was one draw from this range. Any seed in
0–9 gives a defensible-looking accuracy between 0.90 and 1.00, and one seed
gives a perfect 100%. A claim of "97% accuracy" on 63 test patients carries
an uncertainty of roughly ±3 points from the split alone — before any of the
cleaning biases in Section 2 are counted.

### 6.7 Learning curve (Decision Tree; added validation)

Chart: `outputs/figures/learning_curve_dt.png`. Train sizes 25, 81, 138, 194,
251; scoring F1 (macro), 5-fold CV.

| Training examples | Train F1 | Validation F1 |
|---|---|---|
| 25 | 1.0000 | 0.3431 |
| 81 | 1.0000 | 0.3431 |
| 138 | 1.0000 | 0.7852 |
| 194 | 1.0000 | 0.9521 |
| 251 | 1.0000 | 0.9649 |

The tree memorises the training set at every size (train F1 = 1.0000) while
validation F1 is terrible (0.34) until ~140 training examples and only then
climbs. The model is heavily overfit at small data sizes and only looks
stable because the full 251 training rows are just enough — another sign
that 400 rows is too little data to trust.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (29 files)

| File | Content |
|---|---|
| `eda05_target_balance.png` | Target bar chart (ckd 250 vs notckd 150) |
| `eda08_histograms.png` | Histograms of all 14 numeric features |
| `eda09_boxplots.png` | Boxplots of all 14 numeric features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (raw numeric data) |
| `eda12_age_by_target.png` | Age distribution by classification |
| `eda13_hemo_by_target.png` | Haemoglobin distribution by classification |
| `eda14_pcv_by_target.png` | Packed cell volume by classification |
| `eda15_age_vs_bp.png` | Age vs blood pressure, coloured by classification |
| `eda16_hemo_vs_pcv.png` | Haemoglobin vs pcv, coloured by classification |
| `eda17_hemo_box_by_target.png` | Boxplot, haemoglobin by classification |
| `eda18_age_box_by_target.png` | Boxplot, age by classification |
| `eda20_pairplot.png` | Pair plot (age, bp, bgr, hemo) |
| `eda21_rbc_by_target.png` | Red blood cells by classification |
| `eda22_pc_pcc_by_target.png` | Pus cell / pus cell clumps by classification |
| `eda23_htn_dm_cad_by_target.png` | Hypertension / diabetes / CAD by classification |
| `eda24_appet_pe_ane_ba_by_target.png` | Appetite / edema / anaemia / bacteria by classification |
| `eda25_feature_target_corr.png` | Ranked correlation of each feature with CKD |
| `eda26_age_bands.png` | CKD rate by age band |
| `eda27_hemo_bins.png` | CKD rate by haemoglobin bin |
| `eda28_albumin_levels.png` | CKD rate by albumin level |
| `eda29_sg_levels.png` | CKD rate by specific gravity |
| `eda30_missing_by_target.png` | Missing values per column, split by classification |
| `correlation_heatmap_cleaned.png` | Correlation heatmap, cleaned data (seaborn, replaces dython) |
| `confusion_matrices.png` | Confusion matrices, all 4 models |
| `roc_curves.png` | ROC curves, all 4 models |
| `feature_importance.png` | Decision Tree feature importance |
| `learning_curve_dt.png` | Decision Tree learning curve (F1 macro) |
| `tuning_bagging_n.png` | Bagging test accuracy vs n_estimators |
| `seed_sensitivity.png` | Test accuracy vs split seed, all 4 models |

### Tables — `outputs/tables/` (19 files)

| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Target counts after tab fix |
| `missing_zero_counts.csv` | Literal NaNs and `?` counts per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix (raw numeric data) |
| `correlation_matrix_cleaned.csv` | Full correlation matrix (cleaned data) |
| `group_means_by_target.csv` | Mean per feature, by target, with difference |
| `eda25_feature_target_corr.csv` | Ranked correlation of each feature with CKD |
| `eda26_age_bands.csv` | Patient counts and CKD rate by age band |
| `eda27_hemo_bins.csv` | Patient counts and CKD rate by haemoglobin bin |
| `eda28_albumin_levels.csv` | Patient counts and CKD rate by albumin level |
| `eda29_sg_levels.csv` | Patient counts and CKD rate by specific gravity |
| `eda30_missing_by_target.csv` | Missing counts per column, split by target |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — 4 models |
| `cv_table.csv` | 5-fold CV accuracy and F1 (macro), 4 models |
| `classification_report.csv` | Precision, recall, F1 per class, 4 models |
| `feature_importance.csv` | Decision Tree feature importance |
| `tuning_results.csv` | Bagging n_estimators sweep results |
| `seed_sensitivity.csv` | Test accuracy per split seed (0–9), 4 models |

### Other files in this folder

| File | Content |
|---|---|
| `ckd-prediction-97.ipynb` | **The new notebook** — 61 code cells, 0 markdown cells, executed, no errors |
| `ckd-prediction-97-accuracy.ipynb` | **Not in this folder** — the original Kaggle notebook is in `../_source-archive/09-ckd-prediction-97/` for audit only |
| `data/kidney_disease.csv` | The dataset (400 rows, Kaggle `mansoordaku/ckdisease`) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **No source claim to verify against.** The downloaded source file has no
   stored outputs, so "97% accuracy" cannot be checked from the file. It is
   the Kaggle page title only. The reproduced numbers stand on their own.
2. **Tiny test set.** 63 patients; one patient is ~1.6 accuracy points.
   The same pipeline scores 0.9365–1.0000 across split seeds (Section 6.6).
   Treat 0.9683 as one draw, not as the model's accuracy.
3. **Small, old, single-source dataset.** 400 patients from one UCI dataset
   (collected in India, published 2015). Results do not generalise to other
   hospitals, populations, or modern lab practice.
4. **Outlier removal deletes the sickest patients.** 86 rows removed, all
   CKD — 34% of the CKD class. The reported accuracy is measured on the
   remaining, easier patients.
5. **Near-separable features.** Haemoglobin ≤ 12, any albumin, and specific
   gravity ≤ 1.015 each predict CKD almost perfectly on their own. The high
   accuracy reflects the dataset, not modelling skill, and would collapse on
   patients near the decision boundary.
6. **Missingness leaks the target.** Missing tests are concentrated in CKD
   patients (Section 2), and mode imputation fills 38% of `rbc` with a
   single value. The imputation is part of the baseline and is kept, but it
   is not a clinically honest way to handle missing labs.
7. **No scaling, unstratified split, no threshold tuning.** k-NN runs on raw
   units; the split is not stratified (seed 42 happens to be balanced, other
   seeds need not be); the 0.5 decision threshold was never tuned; no
   calibration and no external test set were used.
8. **Decision Tree overfits.** Train F1 is 1.0000 at every training size
   (Section 6.7); the tree memorises. Bagging mitigates this but does not
   remove the small-data problem.
9. **Not a medical device.** This is a learning / portfolio notebook. It must
   not be used to diagnose kidney disease or to make treatment decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 09-ckd-prediction-97

# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  ckd-prediction-97.ipynb \
  --output ckd-prediction-97.ipynb \
  --ExecutePreprocessor.timeout=900
```

The notebook reads `data/kidney_disease.csv` if present; if the file is missing
it downloads the Kaggle dataset `mansoordaku/ckdisease` with the Kaggle CLI.
Running it regenerates all files under `outputs/figures/` and `outputs/tables/`.
Runtime is about 15–20 minutes on this VM (Bagging fits dominate; the VM was
heavily loaded by parallel work during verification).

**Reproducibility note (29 November 2026):** two plain `nbconvert --execute`
runs failed part-way with `OSError: [Errno 122] Disk quota exceeded` while
other agents were downloading large datasets in parallel — the home-directory
quota flaps under parallel load even though the disk itself has free space.
The verified execution was therefore done with a resumable per-cell runner
(`/tmp/run_ckd_resumable.py`, not part of this repo) that keeps one kernel
alive, saves the notebook after every cell, and retries a cell in the same
kernel when a write hits the quota. The notebook it produced is identical in
content to what `nbconvert --execute` produces; only the execution mechanism
differed. If your run hits the same quota error, wait for the parallel
downloads to finish and re-run.

---

## 10. License / attribution

- **Source notebook** (Alex Tan3344, Kaggle, published 2023-02-24):
  Apache License 2.0. Source: https://www.kaggle.com/code/alextan3344/ckd-prediction-97-accuracy
- **Dataset:** Chronic Kidney Disease, Kaggle `mansoordaku/ckdisease`
  (UCI CKD dataset, 400 rows).
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms as
  the source. If you reuse this notebook, please credit the original Kaggle
  author (Alex Tan3344) and link the source notebook above.
