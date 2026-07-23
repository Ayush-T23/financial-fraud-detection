# 🛡️ Financial Fraud Detection Model
### Data Science & Analytics | Amdox Technologies | Project ID: AMX-DS-2026

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red?logo=streamlit)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Project Overview

A complete end-to-end **Financial Fraud Detection System** built using Machine Learning and Data Analytics. The system identifies suspicious credit card transactions from a highly imbalanced real-world dataset, evaluates model performance using appropriate metrics, and delivers insights through an interactive Streamlit dashboard.

> **Dataset:** [ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 492 fraudulent (0.17%)

---

## 🎯 Problem Statement

Credit card fraud causes billions in losses annually. The core ML challenge here is **extreme class imbalance** — only 0.17% of transactions are fraud. A naive model predicting "Legitimate" for everything scores 99.83% accuracy while catching **zero fraud**. This project solves that using SMOTE balancing and recall-focused evaluation.

---

## 📁 Project Structure

```
financial-fraud-detection/
│
├── 01_Data_Cleaning_EDA.ipynb     # Stage 1: Data cleaning + exploratory analysis
├── 02_Model_Building.ipynb        # Stage 2: Preprocessing, SMOTE, model training & evaluation
├── app.py                         # Stage 3: Streamlit interactive dashboard
├── requirements.txt               # All dependencies
└── README.md
```

> **Note:** `creditcard.csv` and `.pkl` files are not included in this repo.
> Download the dataset from Kaggle and run the notebooks in order to regenerate them.

---

## 🔄 Pipeline

```
creditcard.csv
      │
      ▼
┌─────────────────────────────┐
│  01_Data_Cleaning_EDA.ipynb │  → Missing values, duplicates, outliers, EDA visualizations
└──────────────┬──────────────┘
               │ creditcard_cleaned.csv
               ▼
┌─────────────────────────────┐
│  02_Model_Building.ipynb    │  → Scaling → SMOTE → Train → Evaluate → Export .pkl
└──────────────┬──────────────┘
               │ fraud_model.pkl + scaler.pkl + model_columns.pkl
               ▼
┌─────────────────────────────┐
│  app.py  (Streamlit)        │  → EDA charts + Model metrics + Live prediction
└─────────────────────────────┘
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | Kaggle / ULB Machine Learning Group |
| Total Transactions | 2,84,807 |
| Fraudulent | 492 (0.17%) |
| Legitimate | 2,84,315 (99.83%) |
| Features | 31 columns |
| Missing Values | None |

**Features:**
- `V1–V28` — PCA-anonymized features (real bank data, privacy protected)
- `Time` — Seconds elapsed since first transaction
- `Amount` — Transaction amount in Euros
- `Class` — Target variable (0 = Legitimate, 1 = Fraud)

---

## 🧹 Stage 1 — Data Cleaning & EDA

**Notebook:** `01_Data_Cleaning_EDA.ipynb`

**Cleaning steps:**
- ✅ Checked for missing values — none found
- ✅ Checked for duplicate rows — removed if any
- ✅ Validated data types — all numeric, no encoding needed
- ✅ Outliers in Amount — **retained intentionally** (extreme amounts signal fraud)

**EDA performed:**
- Class imbalance visualization (pie chart + count plot)
- Transaction amount distribution by class
- Transaction volume over time (48-hour window)
- Feature correlation heatmap
- Top discriminating feature KDE plots

---

## 🤖 Stage 2 — Model Building

**Notebook:** `02_Model_Building.ipynb`

### Preprocessing
- Scaled `Time` and `Amount` using `StandardScaler`
- Stratified 80/20 train-test split (preserves 0.17% fraud ratio)

### Handling Class Imbalance — SMOTE
```
Before SMOTE → Legitimate: 227,451 | Fraud: 394
After SMOTE  → Legitimate: 227,451 | Fraud: 227,451
```
SMOTE generates **synthetic fraud examples** by interpolating between existing ones.
Applied **only to training data** — test set kept at real-world ratio.

### Models Trained & Compared

| Model | Role | ROC-AUC | PR-AUC | Fraud Recall | Fraud Precision |
|---|---|---|---|---|---|
| Logistic Regression | Baseline | ~0.97 | ~0.70 | ~90% | ~6–10% |
| **XGBoost** | **Final Model ✅** | **~0.97** | **~0.80** | **~87%** | **~59%** |
| LightGBM | Comparison | ~0.97 | ~0.79 | ~85% | ~55% |

### Why XGBoost was selected
- Best PR-AUC and Precision among all three
- Handles non-linear fraud patterns that Logistic Regression cannot
- Strong recall (87%) with significantly better precision than baseline

### Why NOT Accuracy
```
Accuracy = 99.88% ← meaningless (dominated by 56,864 legitimate rows)
Fraud F1  = 0.705  ← the number that actually matters
```

**Metrics used:** ROC-AUC, PR-AUC, Precision, Recall, F1-Score (fraud class)

---

## 📈 Results

```
XGBoost on held-out test set (20%, stratified, never seen during training):

ROC-AUC         :  0.9670
PR-AUC          :  0.8037
Fraud Recall    :  87%      (of all real fraud, 87% caught)
Fraud Precision :  59%      (of flagged fraud, 59% was actually fraud)
Fraud F1-Score  :  0.705
```

---

## 🖥️ Stage 3 — Streamlit Dashboard

**File:** `app.py` | Amdox dark theme (Orange `#F47920` + Black `#0D0D0D`)

### Pages

| Page | Contents |
|---|---|
| Overview | KPI metrics, class distribution chart, project pipeline, why-not-accuracy explainer |
| EDA | Amount histograms (adjustable slider), time volume chart, feature correlation, top feature distributions |
| Model Performance | ROC curve, PR curve, confusion matrix, feature importance, live metrics |
| Live Prediction | Score real dataset samples or manually entered transactions in real time |

---

## ⚙️ Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/financial-fraud-detection.git
cd financial-fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project folder.

### 4. Run notebooks in order
```
Open and run: 01_Data_Cleaning_EDA.ipynb   → generates creditcard_cleaned.csv
Open and run: 02_Model_Building.ipynb      → generates fraud_model.pkl, scaler.pkl, model_columns.pkl
```

### 5. Launch the dashboard
```bash
streamlit run app.py
```

---

# AMDOX Technologies — Financial Fraud Detection Dashboard

Real-time fraud visualization, model analytics, and transaction scoring, built by Amdox Technologies.

**Project:** AMX-DS-2026
**Dataset:** ULB Credit Card Fraud
**Model:** XGBoost + SMOTE
**Stack:** Python, Streamlit

---

## Overview

The dashboard summarizes the full pipeline — data cleaning, model building, and deployment — alongside headline fraud statistics and the legitimate/fraud class split.

- **Total Transactions:** 283,726
- **Fraudulent:** 473
- **Fraud Rate:** 0.167%
- **Avg Fraud Amount:** $123.87

![Overview](screenshots/S1.png)

---

## Exploratory Data Analysis

Interactive EDA covering transaction amount distributions, time-based patterns, and feature correlations, with an adjustable display cap for outlier control.

![Exploratory Data Analysis](screenshots/S2.png)

---

## Model Performance

Metrics computed on the held-out test set (20%, stratified), including the confusion matrix and ROC curve.

- **ROC-AUC:** 0.9684
- **PR-AUC:** 0.8022
- **Fraud Recall:** 81.1%
- **Fraud Precision:** 51.0%

![Model Performance](screenshots/S3.png)

---

## Live Transaction Prediction

Score any transaction in real time using the trained XGBoost model — either by drawing a random sample from the dataset or via manual entry.

![Live Transaction Prediction](screenshots/S4.png)

---

## Pipeline

1. **Data Cleaning & EDA** — `01_Data_Cleaning_EDA.ipynb`
2. **Model Building** — `02_Model_Building.ipynb` · XGBoost + SMOTE
3. **Dashboard** — `app.py` · Streamlit · Amdox Brand

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| Pandas, NumPy | Data manipulation |
| Matplotlib, Seaborn | Visualizations |
| Scikit-learn | Preprocessing, metrics, Logistic Regression |
| XGBoost | Final fraud detection model |
| LightGBM | Comparison model |
| Imbalanced-learn | SMOTE oversampling |
| Joblib | Model serialization |
| Streamlit | Interactive dashboard |

---

## 👤 Author

**Ayush Tiwari**
Data Science Intern — Amdox Technologies
Project ID: AMX-DS-2026

---

## 📄 License

This project is for educational and internship purposes.
Dataset credits: [ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
