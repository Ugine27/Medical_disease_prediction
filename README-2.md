# Medical Disease Prediction and Recommendation System
### NLP + Naive Bayes | Google Colab | v3

---

## What This Project Does

A patient types how they feel in plain English:

> *"I feel dizzy and nauseous with a high fever"*

The system:
1. Extracts the relevant symptoms using an NLP pipeline
2. Predicts the most likely disease using Naive Bayes
3. Returns a disease description, severity level, and up to 4 precautions

---

## Datasets

| File | Rows | Purpose |
|---|---|---|
| `dataset.csv` | 4,920 | Disease label + up to 17 symptom columns |
| `symptom_Description.csv` | 41 | Plain-English description per disease |
| `symptom_precaution.csv` | 41 | Up to 4 precautions per disease |
| `Symptom-severity.csv` | 133 | Severity weight (1–7) per symptom |

All column names are detected dynamically — nothing is hardcoded.

---

## Libraries

| Library | Use |
|---|---|
| `pandas`, `numpy` | Data loading and feature engineering |
| `scikit-learn` | BernoulliNB, MultinomialNB, metrics, cross-validation |
| `matplotlib`, `seaborn` | Visualisations |
| `nltk` | Tokenization, lemmatization, stop-word removal |

All libraries come pre-installed in Google Colab.

---

## How to Run

1. Open [Google Colab](https://colab.research.google.com)
2. Upload `Medical_Disease_Prediction_v3.ipynb`
3. Run **Step 0** — upload your ZIP when prompted
4. Go to **Runtime → Run all**
5. Scroll to **Step 9** to use the interactive prediction widget

---

## System Architecture

```
Patient types free text
        |
        v
[ NLP Pipeline ]
  - Tokenization
  - Stop-word removal
  - Lemmatization
  - 3-layer symptom matching:
      Layer 1: Synonym map       ("dizzy" -> "dizziness")
      Layer 2: Exact token match ("vomiting" -> "vomiting")
      Layer 3: Part-index match  (token >= 5 chars only)
        |
        v
[ Feature Engineering ]
  - Binary matrix (0/1)           -> BernoulliNB
  - Severity-weighted matrix      -> MultinomialNB
  - 40% symptom dropout applied to both
        |
        v
[ Naive Bayes Classifier ]
  BernoulliNB  vs  MultinomialNB
        |
        v
[ Recommendation Engine ]
  Disease description + Severity level + Precautions
```

---

## Two Bugs Fixed in v3

### Bug 1 — MNB gave 100% accuracy

**Root cause:** The raw dataset has 4,920 rows but only 304 unique symptom
combinations. Every disease repeats ~120 times with identical symptoms. A
random train/test split places near-duplicate rows on both sides, so the
model memorises rather than generalises.

Previous attempts to fix this with Gaussian noise failed because
`np.clip(..., 0, None)` preserved the relative ordering of weighted
features — MNB still saw perfectly separable classes.

**Fix — 40% symptom dropout:**
Each symptom present in a row has a 40% chance of being removed before
any splitting. This simulates a patient not mentioning every symptom,
breaks perfect separability, and is realistic.

Result: both BNB and MNB now achieve ~95.5% accuracy consistently.

---

### Bug 2 — "dizzy nauseous" matched "continuous_feel_of_urine"

**Root cause — three compounding failures:**

| Failure | Explanation |
|---|---|
| TF-IDF had no "dizzy" or "nauseous" | Corpus only contained "dizziness" and "nausea" |
| Substring match caught "feel" | "feel" is a word-part of "continuous_feel_of_urine" |
| No minimum token length | Short words like "and", "of", "red" triggered false matches |

**Fix — 3-layer matching with guardrails:**

- **Layer 1 (Synonym map):** 60+ hand-curated mappings from everyday words
  to canonical symptom names. "dizzy" → "dizziness", "nauseous" → "nausea",
  "itchy" → "itching", etc. Highest priority.
- **Layer 2 (Exact match):** Token exactly equals a symptom name (underscores
  removed). Catches direct hits like "vomiting", "headache", "fatigue".
- **Layer 3 (Part-index):** Token must be **at least 5 characters** AND must
  not be in the stop-token blocklist ("feel", "have", "and", "with", "pain",
  etc.). Prevents generic words from triggering false symptom matches.

Result: "I feel dizzy nauseous" → `['dizziness', 'nausea']` ✓

---

## Model Performance (v3)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| BernoulliNB | ~95.5% | ~95.6% | ~95.5% | ~95.7% |
| MultinomialNB | ~95.5% | ~95.6% | ~95.5% | ~95.6% |

5-fold Stratified CV: BNB 95.8% ± 0.6%, MNB 95.7% ± 0.5%

These are honest numbers. The previous ~100% was caused by data leakage
from near-duplicate rows appearing in both train and test sets.

---

## Project Structure

```
medical_project/
├── Medical_Disease_Prediction_v3.ipynb   <- main notebook
├── README.md                             <- this file
└── data/                                 <- your CSV files (uploaded via ZIP)
    ├── dataset.csv
    ├── symptom_Description.csv
    ├── symptom_precaution.csv
    └── Symptom-severity.csv
```

---

## Workflow Summary

| Step | What happens |
|---|---|
| 0 | Upload ZIP, auto-extract, locate CSVs by keyword glob |
| 1 | Load all four datasets, detect column names dynamically |
| 2 | EDA: class distribution, top symptoms, severity analysis |
| 3 | Feature engineering + 40% symptom dropout |
| 4 | Train BernoulliNB and MultinomialNB (75/25 split) |
| 5 | Evaluate: accuracy, precision, recall, F1, confusion matrix |
| 6 | 5-fold stratified cross-validation |
| 7 | Visualisations: metric comparison, co-occurrence heatmap |
| 8 | NLP pipeline: synonym map + part-index matching |
| 9 | Interactive prediction: free text or symptom list |
| 10 | Summary and key design decisions |

---

## Disclaimer

This project is for **educational and portfolio purposes only**.
It must never be used as a substitute for professional medical diagnosis or advice.
