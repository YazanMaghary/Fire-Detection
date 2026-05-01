# 🔥 Smoke Detection — Fire Alarm Prediction

**Author:** Yazan Maghary
**Date:** 04/28/2026
**Data Source:** [Kaggle.com](https://www.kaggle.com/datasets/deepcontractor/smoke-detection-dataset)

---

## 📋 Project Overview

This project builds a machine learning model to detect smoke and predict fire alarms using IoT sensor data. The goal is to correctly identify fire events with high recall — ensuring fires are rarely missed.

---

## 📁 Repository Structure

```
├── data/
│   └── smoke_detection_iot_BELT.csv
├── smoke_detection.ipynb
└── README.md
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Rows** | 62,633 |
| **Features** | 14 |
| **Target** | Fire Alarm (0 = No Alarm, 1 = Alarm) |
| **Feature Types** | 2 string, 5 int, 8 float |
| **Null Values** | Temperature, Humidity, Raw H2 |

### Features

| Feature | Type | Description |
|---|---|---|
| Temperature[C] | float | Ambient temperature |
| Humidity[%] | float | Relative humidity |
| eCO2[ppm] | int | CO2 concentration |
| Raw H2 | float | Raw hydrogen sensor reading |
| Raw Ethanol | str | Ethanol level (Very Low / Low / Medium / High) |
| Pressure[hPa] | str | Air pressure level |
| PM1.0 / PM2.5 | float | Particulate matter |
| NC0.5 / NC1.0 / NC2.5 | float | Particle number concentration |
| CNT | int | Sensor count |

### Target Distribution

```
Alarm    (1) → 71.4%
No Alarm (0) → 28.5%
```
> Mild imbalance — no resampling needed ✅

---

## 🔍 Table of Contents

1. [Importing Libraries](#importing-libraries)
2. [Load The Data Set](#load-the-data-set)
3. [Check And Display The Data](#check-and-display-the-data)
4. [Data Cleaning](#data-cleaning)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Feature Engineering](#feature-engineering)
7. [Modeling And Evaluation](#modeling-and-evaluation)

---

## 🧹 Data Cleaning

- Dropped `Unnamed: 0` (index column) and `UTC` (timestamp)
- Null values found in:
  - `Temperature[C]` — imputed with **median**
  - `Humidity[%]` — imputed with **median**
  - `Raw H2` — imputed with **median** (contains outliers)
- Fixed typo: `Beam` → `Bream` in Species column
- Removed rows where `Weight == 0` (biologically impossible)

---

## 📈 Exploratory Data Analysis

### Key Findings

- **Raw Ethanol** shows a strong relationship with Fire Alarm:
  - `Low` and `Medium` levels → ~90% Alarm rate 🔥
  - `High` and `Very Low` → ~5% Alarm rate ✅
  - Non-linear relationship → tree-based models handle this well

- **Raw H2** shows weak correlation with Fire Alarm — small difference between group means

- **Target is mildly imbalanced** (71/29) — no balancing required

---

## ⚙️ Feature Engineering

### Preprocessing Pipeline

```python
# Numeric → Impute (median) + StandardScaler
# Ordinal → OrdinalEncoder + StandardScaler
# Dropped: Unnamed:0, UTC
```

| Column Type | Columns | Treatment |
|---|---|---|
| **Numeric** | Temperature, Humidity, eCO2, Raw H2, PM1.0, PM2.5, NC0.5, NC1.0, NC2.5, CNT, Pressure | Median Imputer + StandardScaler |
| **Ordinal** | Raw Ethanol (Very Low→Low→Medium→High) | OrdinalEncoder + StandardScaler |

---

## 🤖 Modeling

Two models were trained and evaluated:

| Model | Approach |
|---|---|
| **Logistic Regression** | Baseline model with scaling pipeline |
| **Random Forest Classifier** | Tuned with RandomizedSearchCV |

### Best Hyperparameters (Random Forest)

```python
RandomForestClassifier(
    n_estimators      = 100,
    max_depth         = 10,
    min_samples_split = 10,
    min_samples_leaf  = 4,
    max_features      = 'sqrt'
)
```

---

## 📉 Model Evaluation

### Logistic Regression Results

| Metric | Train | Test |
|---|---|---|
| Accuracy | ~0.95 | ~0.95 |
| Alarm Recall | **0.98** | **0.98** |
| Alarm Precision | 0.85 | 0.85 |

> High recall (0.98) — catches 98% of real fires ✅
> 15% false alarm rate — acceptable trade-off for safety 🔥

---

### Random Forest — Final Results ⭐

| Metric | Training | Testing | Gap |
|---|---|---|---|
| **Accuracy** | 0.96 | 0.96 | 0.00 ✅ |
| **Macro F1** | 0.96 | 0.95 | 0.01 ✅ |
| **Alarm Recall** | 0.97 | 0.97 | 0.00 ✅ |
| **Alarm Precision** | 0.98 | 0.97 | 0.01 ✅ |

### Key Observations

* **No Overfitting** — Training and Testing metrics are nearly identical, with a gap of only 0.01 across all metrics ✅
* **High Alarm Recall (0.97)** — The model correctly detects 97% of real fire events, meaning only 3% go undetected 🔥
* **High Alarm Precision (0.97)** — 97% of predicted alarms are real fires, keeping false alarms very low ✅
* **Balanced Performance** — Consistent results across both classes (No Alarm: F1=0.93, Alarm: F1=0.97) ✅

---

## ✅ Conclusion

> The tuned Random Forest model achieves **96% accuracy** with **no overfitting**, making it a strong and reliable solution for fire alarm prediction. The high recall of **0.97** ensures that fires are rarely missed — the most critical requirement for any safety detection system. 🎯

---

## 🛠️ Technologies Used

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Pandas](https://img.shields.io/badge/Pandas-2.0-green)
![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-1.3-orange)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12-lightblue)

```
Python • Pandas • NumPy • Scikit-Learn • Seaborn • Matplotlib
```
