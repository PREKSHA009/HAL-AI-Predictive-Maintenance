# HAL Predictive Maintenance — NASA C-MAPSS Engine RUL Prediction

**Hindustan Aeronautics Limited Internship Project**  
*Predictive Maintenance for Aircraft Turbofan Engines Using Machine Learning*

---

## Project Overview

This project implements an end-to-end predictive maintenance pipeline for predicting the **Remaining Useful Life (RUL)** of aircraft turbofan engines. The system uses the NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset to train three machine learning regression models — **Random Forest**, **XGBoost**, and **Support Vector Regression (SVR)** — and provides an interactive Streamlit dashboard for real-time RUL prediction and engine health monitoring.

The project is designed to demonstrate core competencies in data engineering, feature engineering, machine learning model development, and aerospace domain knowledge — suitable for an undergraduate-level internship submission at HAL.

---

## Key Results (FD001)

| Model           | RMSE   | MAE    | R²      | NASA Score |
|-----------------|--------|--------|---------|------------|
| Random Forest   | 13.49  | 10.23  | 0.9026  | 10,464     |
| XGBoost         | 13.03  | 10.00  | 0.9092  | 9,619      |
| **SVR (Best)**  | **12.76** | **9.81** | **0.9129** | **8,462** |

> **Note:** The NASA PHM08 scoring function penalizes late predictions (overestimating RUL) 10x more heavily than early predictions, reflecting the safety-critical nature of aircraft engine deployment.

---

## Dataset

The NASA C-MAPSS dataset simulates turbofan engine degradation under various operational conditions and fault modes [1]. It consists of four subsets:

| Subset | Operating Conditions | Fault Modes |
|--------|---------------------|-------------|
| FD001  | Single              | Single      |
| FD002  | Multiple            | Single      |
| FD003  | Single              | Two         |
| FD004  | Multiple            | Two         |

Each subset contains training data (engines run-to-failure) and test data (engines stopped at random points before failure). Each row represents one operational cycle with 21 sensor readings and 3 operational settings.

**Data Source:** [NASA PHMSociety C-MAPSS Dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

---

## Pipeline Architecture

The system follows a modular, end-to-end pipeline:

```
Raw C-MAPSS Data → Preprocessing → Feature Engineering → Model Training → Evaluation → Dashboard
```

### Architecture Diagram

![System Architecture](architecture/system_architecture.png)

### Pipeline Flow

![Pipeline Flow](architecture/pipeline_flow.png)

---

## Project Structure

```
hal_predictive_maintenance/
├── app.py                      # Streamlit interactive dashboard
├── train_pipeline.py           # End-to-end training pipeline
├── eda_analysis.py             # Exploratory data analysis script
├── data/                       # C-MAPSS dataset files (FD001-FD004)
├── src/
│   ├── __init__.py
│   ├── config.py               # Hyperparameters and constants
│   ├── logger.py               # Logging setup
│   ├── preprocessing.py        # Data loading, cleaning, scaling
│   ├── feature_engineering.py  # EMA, rolling stats, delta features
│   ├── models.py               # RF, XGBoost, SVR training & evaluation
│   ├── prediction.py           # Inference utilities
│   └── visualization.py        # Plotting functions
├── models/                     # Saved model artifacts (Joblib)
│   ├── FD001/
│   ├── FD002/
│   ├── FD003/
│   └── FD004/
├── visualizations/             # Generated EDA and evaluation plots
│   ├── FD001/
│   ├── FD002/
│   ├── FD003/
│   └── FD004/
├── architecture/               # System architecture diagrams
│   ├── system_architecture.png
│   ├── pipeline_flow.png
│   └── model_comparison.png
├── reports/                    # Documentation
│   ├── engineering_decisions.md
│   ├── literature_review.md
│   └── README.md
└── logs/                       # Training logs
```

---

## Installation

```bash
# Clone or extract the project
cd hal_predictive_maintenance

# Install dependencies
pip install numpy pandas scikit-learn xgboost shap matplotlib seaborn streamlit joblib
```

---

## Usage

### 1. Train Models

```bash
python train_pipeline.py FD001
python train_pipeline.py FD002
python train_pipeline.py FD003
python train_pipeline.py FD004
```

Each command trains all three models on the specified subset, generates EDA visualizations, evaluates performance, and saves model artifacts.

### 2. Exploratory Data Analysis

```bash
python eda_analysis.py
```

Generates comprehensive EDA visualizations for all four subsets including sensor trends, correlation heatmaps, RUL distributions, and lifecycle analysis.

### 3. Launch Dashboard

```bash
streamlit run app.py
```

Opens an interactive aerospace dashboard with engine health monitoring, real-time RUL prediction, model comparison, and literature review.

---

## Key Engineering Decisions

### RUL Capping
The RUL target is capped at 130 cycles to prevent models from learning spurious patterns during the healthy (non-degrading) phase of engine operation.

### Sliding Window Approach
A window size of 30 cycles is used to flatten temporal sensor data into feature vectors, allowing tree-based models to capture degradation trends.

### Feature Engineering
From 15 selected sensors, we generate 5 feature types per sensor (original, EMA, rolling mean, rolling std, delta), producing 75 engineered features per window.

### Model Selection
- **Random Forest** — Robust baseline with built-in feature importance
- **XGBoost** — High-performance gradient boosting with early stopping
- **SVR** — Kernel-based regression with excellent small-sample performance

For detailed justification, see [engineering_decisions.md](reports/engineering_decisions.md).

---

## Documentation

| Document                  | Description                              |
|---------------------------|------------------------------------------|
| [README.md](README.md)    | This file — project overview and usage   |
| [engineering_decisions.md](reports/engineering_decisions.md) | Algorithm justification with evidence |
| [literature_review.md](reports/literature_review.md) | 17-paper comparative literature survey |
| [architecture/](architecture/) | System architecture diagrams (PNG + Mermaid) |
| [reports/](reports/) | All technical reports and documentation |

---

## Literature Review

A comprehensive literature review of 17 research papers on C-MAPSS RUL prediction is available in [reports/literature_review.md](reports/literature_review.md). The review covers approaches ranging from physics-based models to deep learning architectures, with a detailed comparison table of RMSE and NASA Score metrics.

---

## References

[1] Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *IEEE International Conference on Prognostics and Health Management (PHM08)*.

[2] NASA Prognostics Center of Excellence. C-MAPSS Data Set Repository. https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

---

*Built with Python, Scikit-learn, XGBoost, and Streamlit.*  
*© 2026 Hindustan Aeronautics Limited Internship Project*
