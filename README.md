# Early Warning for Failing Students

An end-to-end machine learning mini project. After the first grading period, it flags secondary-school students who are at risk of failing the final Mathematics grade, so an advisor can offer support early.

Everything (loading, checks, modelling, evaluation, error analysis) is in one notebook: [`student_failure_early_warning.ipynb`](student_failure_early_warning.ipynb). It is saved with all outputs visible.

---

## 1. Problem definition

**The real-world problem.** In many schools, students only discover they have failed a course when the final grade comes out, and by then it is too late to help. Advisors and teachers have limited tutoring time, so they need to know early in the year which students are most likely to fail. The first-period grade is a strong warning sign, but it is not the whole picture: background, study habits and past failures also matter, and borderline students are easy to overlook.

**The exact question the model answers.**
> At the end of the first grading period, will this student fail the final Mathematics grade?

**Target column:** `fail`, a yes/no column built from the dataset's final grade `G3`:

| `fail` | meaning |
|---|---|
| 1 | final grade `G3 < 10` (below the pass mark of 10 on the Portuguese 0-20 scale) |
| 0 | final grade `G3 >= 10` (passed) |

This is a **classification** problem with two classes.

**Who uses the output and what decision it supports.** A school **academic advisor**, at the end of the first grading period. The model gives a list of flagged students. The advisor uses it to decide **which students to invite to extra tutoring or a support meeting first**. The model does not decide anything about a student. It only helps the advisor decide where to look first.

**Inputs allowed (leak check).** For every column we asked: *"will I know this value at the moment the advisor decides?"*
* `G1` (first-period grade): **known**, so it is used.
* `G2` (second-period grade): **not yet known**, so it is removed.
* `G3` (final grade): **this is the answer**, so it is removed after building `fail`.
* The other 30 columns (school, age, family, study time, past failures, absences, etc.) are known at decision time and are used.

---

## 2. Data

| | |
|---|---|
| **Name** | Student Performance (Mathematics course, `student-mat.csv`) |
| **Source** | UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/320/student+performance |
| **Authors** | P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, 2008 |
| **Licence** | CC BY 4.0 (redistribution allowed with attribution, so a copy is included in `data/`) |
| **Size** | 395 rows (students) × 33 columns (16 numeric, 17 text) |
| **Collected from** | Two Portuguese secondary schools (Gabriel Pereira "GP" and Mousinho da Silveira "MS"), school reports and questionnaires |

Class balance: **265 passed (67.1%)**, **130 failed (32.9%)**.

![Grade distributions](figures/grade_distributions.png)

---

## 3. Methodology

### 3.1 Data checks and cleaning
| Check | Result | Action and justification |
|---|---|---|
| Empty cells | 0 | None needed. A **median** imputer (numbers) and **most-frequent** imputer (text) are kept in the pipeline, fitted on training rows only, so the code still works if a future file has gaps. The median is used because it is not pulled by extreme values such as very high absence counts. |
| Hidden missing codes (`?`, `NA`, empty strings) | 0 | None needed. |
| Duplicate rows | 0 | None needed. |
| Values outside the documented range (e.g. age 15-22, ratings 1-5, grades 0-20) or unknown categories | 0 in all 33 columns | None needed. As a safety rule, any such value is set to missing and then imputed. This rule uses only fixed documented ranges, so it cannot leak test information. |
| `G3 = 0` (38 students) | Within the valid range, but unusual. All 38 have a real G1 (4 to 12) and **zero recorded absences**; 13 also have `G2 = 0`. | Most likely these students stopped attending or did not sit the final exam, though the data cannot confirm this. They are **kept as `fail = 1`**: for the advisor, a student who dropped out did not pass and is exactly who needed help. |
| Very high absences (up to 75) | Within the documented range (0-93) | Kept as real extreme values. |

### 3.2 Avoiding data leakage
1. The data is split into **training (316 students, 80%)** and **test (79 students, 20%)** sets **before anything is fitted**. The split is stratified so both sets keep the 32.9% fail rate, and uses `random_state=42`.
2. All preprocessing lives inside a scikit-learn `Pipeline`: median/most-frequent imputation, **standardization** of number columns and **one-hot encoding** of text columns. In every cross-validation fold, the medians, means and standard deviations are computed from that fold's training part only.
3. All model and setting choices use **5-fold stratified cross-validation on the training set**. The test set is used **once**, at the very end.

### 3.3 Evaluation metric and why
Only one student in three fails, so **accuracy is misleading**: a model that always says "pass" is 67.1% accurate and catches nobody. The advisor needs two things at once:
* **Recall** (of the students who will fail, how many are flagged): a missed student gets no help.
* **Precision** (of the flagged students, how many really were going to fail): tutoring places are limited.

The main metric is the **F1 score of the `fail` class**, which is high only when recall and precision are both high. Accuracy, recall and precision are reported alongside it.

### 3.4 Baselines
1. **Most frequent class:** always predict "pass" (the required simplest guess).
2. **Teacher's rule of thumb:** flag the student if `G1 < 10`. This is a written rule that needs no learning. A model is only worth using if it beats it.

### 3.5 Models compared (each with a grid of settings)
| Model | Settings searched | Best setting (by CV F1) |
|---|---|---|
| Logistic regression | `C` ∈ {0.01, 0.1, 1, 10} × `class_weight` ∈ {none, balanced} | C = 1, balanced |
| Decision tree | `max_depth` ∈ {2, 3, 4, 6, none} × `min_samples_leaf` ∈ {1, 5, 10} × `class_weight` | depth 6, min leaf 10, balanced |
| Random forest (300 trees) | `max_depth` ∈ {3, 6, none} × `min_samples_leaf` ∈ {1, 5} × `class_weight` | depth 6, min leaf 1, balanced |

**Selection rule (fixed in advance):** the model with the highest mean cross-validated F1 on the training set.

---

## 4. Results

### 4.1 Cross-validation on the training set (used for selection)
| Model | F1 (mean ± std) | Recall | Precision | Accuracy |
|---|---|---|---|---|
| Baseline: always "pass" | 0.000 ± 0.000 | 0.000 | 0.000 | 0.671 |
| Baseline: rule `G1 < 10` | 0.773 ± 0.061 | 0.819 | 0.734 | 0.842 |
| Logistic regression | 0.764 ± 0.034 | 0.847 | 0.705 | 0.829 |
| **Decision tree (selected)** | **0.775 ± 0.040** | 0.857 | 0.718 | 0.836 |
| Random forest | 0.762 ± 0.069 | 0.848 | 0.698 | 0.826 |

![Cross-validation comparison](figures/cv_comparison.png)

All three learned models are within about 0.01 F1 of the written rule. The fold-to-fold spread (0.03 to 0.07) is larger than the gaps between them, so on the training data learning adds little beyond the first-period grade. The decision tree was selected because it has the highest mean CV F1. A tree can also be read: its first question is `G1 <= 10.5`.

### 4.2 Final test set (79 students, 26 of whom failed), evaluated once
| Model | **F1** | Recall | Precision | Accuracy |
|---|---|---|---|---|
| Baseline: always "pass" | 0.000 | 0.000 | 0.000 | 0.671 |
| Baseline: rule `G1 < 10` | 0.731 | 0.731 | 0.731 | 0.823 |
| **Decision tree (selected)** | **0.780** | **0.885** | 0.697 | **0.835** |

![Confusion matrices](figures/confusion_matrices.png)

**Comparison with the baselines, in numbers:**
* Against **always "pass"**, F1 goes from **0.000 to 0.780**, and the model catches **23 of 26** failing students instead of **0**. Accuracy only rises from 0.671 to 0.835, which shows why accuracy alone would hide the difference.
* Against the **rule `G1 < 10`**, F1 rises from **0.731 to 0.780** and recall from **0.731 to 0.885**: 23 students caught instead of 19. Precision falls from **0.731 to 0.697**: 10 false alarms instead of 7.
* **Honest reading:** the gain over the rule comes down to 4 more students caught for 3 more false alarms, on a test set with only 26 failing students. In cross-validation the two were nearly tied (0.775 vs 0.773). The model is best described as **a slightly more cautious version of the first-period-grade rule**, not a big improvement on it.

### 4.3 Error analysis (test set, 13 mistakes)
| First-period grade | Students | Actually failed | Mistakes | Error rate |
|---|---|---|---|---|
| G1 ≤ 7 | 14 | 13 | 1 | 0.07 |
| G1 8-9 | 12 | 6 | 5 | 0.42 |
| G1 10-11 | 22 | 7 | 7 | 0.32 |
| G1 ≥ 12 | 31 | 0 | 0 | 0.00 |

* **Mistakes cluster at the pass mark.** 12 of the 13 mistakes are students with G1 between 8 and 11. No student with G1 ≥ 12 was misclassified.
* **All 10 false alarms just passed.** Every wrongly flagged student finished with G3 = 10 or 11, so the advisor would have spent time on genuinely borderline students.
* **Two of the 3 misses were one point away.** Both had G1 = 10 and finished with G3 = 9.
* **The third miss is an unforeseeable dropout.** This student had G1 = 11 and G3 = 0, with a predicted probability of failing of 0.00. Nothing in period-1 data warns of a sudden dropout. Of the 8 test students with G3 = 0, the model flagged 7.

### 4.4 Results per group (slice table, test set)
| Group | Students | Actually failed | Recall | Precision | Accuracy |
|---|---|---|---|---|---|
| school = GP | 69 | 23 | 0.87 | 0.69 | 0.83 |
| school = MS | 10 | 3 | 1.00 | 0.75 | 0.90 |
| sex = F | 43 | 17 | 0.82 | 0.74 | 0.81 |
| sex = M | 36 | 9 | 1.00 | 0.64 | 0.86 |

No group is clearly served worse. The groups are very small, though (school MS has only 3 failing test students), so this table cannot show that the model is fair. It can only show that no large gap appeared.

### 4.5 Which columns the model relies on
![Column ranking](figures/column_ranking.png)

Shuffling `G1` drops the test F1 by **0.40**. No other column changes it by more than about 0.03 (`famsize` 0.033, `absences` 0.022). These columns go *with* failing in this data. That does not mean they *cause* it.

---

## 5. Limitations

* **Small data.** 395 students in total; the test set has 79 students and only 26 failures. One or two students more or less changes recall by about 4 points. All test numbers carry real uncertainty.
* **Little gain over a simple rule.** Most of the predictive power comes from G1. A school could get most of the benefit from the rule `G1 < 10`; the model's main addition is also flagging students with G1 = 10.
* **One course, two schools, one country, one period.** The data comes from Portuguese schools, a Mathematics course, collected around 2005-2006. It may not hold for other subjects, countries or years (drift). It would need re-checking on local data before any use.
* **Cannot foresee dropouts.** Students who suddenly stop attending (G3 = 0) are only caught if their G1 was already low.
* **Self-reported answers.** Columns such as study time, going out and alcohol use come from questionnaires and may be inaccurate.
* **Sensitive columns.** Inputs include sex, family situation and parents' jobs. In this run, shuffling them did not change the test F1, but any real use must check that flags are not driven by such columns. A larger slice table on real data is needed before adoption.
* **The decision line is 0.5 by default.** If tutoring places are very limited or very plentiful, the threshold should be set from the costs of a miss and a false alarm, using validation data, not the test set.

### Final decision-making stays with a human
This model is a **screening aid**, not a judge. It produces a list of students who *may* need support. The **advisor decides** who is contacted and what help is offered, using what they know about the student, such as attendance, conversations and family circumstances, which the model cannot see. No student should be labelled, graded, placed or denied an opportunity because of this model's output.

---

## 6. How to run

### Step 1: get the code
```bash
git clone https://github.com/<your-username>/student-failure-early-warning.git
cd student-failure-early-warning
```

### Step 2: get the data
The dataset is **already included** at `data/student-mat.csv`, so nothing is needed.
If you delete it, the notebook downloads it from UCI automatically on the next run (internet needed). To download it by hand:
1. Open https://archive.ics.uci.edu/dataset/320/student+performance and click **Download**.
2. Unzip the file. If it contains `student.zip`, unzip that too.
3. Copy `student-mat.csv` into the `data/` folder.

### Step 3: install the requirements (Python 3.10 or newer)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 4: run the notebook
Interactive:
```bash
jupyter notebook student_failure_early_warning.ipynb
```
Then choose **Kernel → Restart & Run All**.

Or from the command line, saving all outputs into the notebook:
```bash
jupyter nbconvert --to notebook --execute --inplace student_failure_early_warning.ipynb
```
The run takes under a minute. Figures are also written to `figures/`. All randomness uses `random_state=42`, so the numbers should match this README. They were produced with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3 and matplotlib 3.11.2. Other library versions may change the last decimal.

---

## Repository structure
```
student-failure-early-warning/
├── README.md                              this file
├── student_failure_early_warning.ipynb    the full project, with outputs
├── requirements.txt                       Python packages
├── data/
│   └── student-mat.csv                    UCI Student Performance (Math), CC BY 4.0
└── figures/                               charts saved by the notebook
```

## Citation
P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* In Proceedings of the 5th Future Business Technology Conference (FUBUTEC 2008), pp. 5-12, Porto, Portugal, April 2008. Dataset: https://doi.org/10.24432/C5TG7T
