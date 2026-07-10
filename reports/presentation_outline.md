# Presentation Outline: Predictive Maintenance for Aircraft Turbofan Engines

## Slide 1: Title Slide
- **Title:** Predictive Maintenance for Aircraft Turbofan Engines Using Machine Learning
- **Subtitle:** NASA C-MAPSS Dataset — RUL Prediction Pipeline
- **Presenter:** [Name]
- **Organization:** Hindustan Aeronautics Limited (HAL) Internship Project
- **Date:** 2026

---

## Slide 2: Problem Statement
- Aircraft engine failures are costly and dangerous
- Traditional scheduled maintenance is inefficient
- Predictive maintenance using sensor data can optimize scheduling
- **Objective:** Predict Remaining Useful Life (RUL) of turbofan engines using ML

---

## Slide 3: Dataset Overview — NASA C-MAPSS
- Commercial Modular Aero-Propulsion System Simulation
- 4 subsets: FD001-FD004 (varying conditions and fault modes)
- 21 sensor readings + 3 operational settings per cycle
- Training: engines run to failure | Test: engines stopped at random points
- Data source: NASA PHMSociety Data Set Repository

---

## Slide 4: Exploratory Data Analysis (EDA)
- Engine lifecycle distribution (varying from 128 to 362 cycles)
- Sensor variance analysis — 9 sensors removed (zero/near-zero variance)
- RUL distribution before and after capping at 130 cycles
- Correlation heatmap showing sensor relationships
- Key insight: degradation signals only appear in the last 30-80 cycles

---

## Slide 5: Preprocessing Pipeline
- **Sensor Selection:** Removed 9 low-variance sensors → 15 remaining
- **RUL Computation:** Piecewise linear degradation with cap at 130 cycles
- **Normalization:** Z-score StandardScaler (fit on train only)
- **Windowing:** 30-cycle sliding window for temporal feature extraction
- Results: 75 engineered features per window

---

## Slide 6: Feature Engineering
- **Original sensors:** 15 base sensor readings
- **EMA features:** Exponential Moving Average (span=10) for trend smoothing
- **Rolling statistics:** Mean and Standard Deviation (window=30)
- **Delta features:** First-order differences for rate of change
- Total: 15 × 5 = 75 features per sliding window
- Key finding: EMA and rolling std features showed highest correlation with RUL

---

## Slide 7: Model Selection
- **Random Forest:** Robust baseline, 200 trees, depth 20
- **XGBoost:** Gradient boosting, 300 estimators, early stopping
- **SVR:** RBF kernel, C=100, epsilon=0.1
- Evaluation split: 80/20 engine-based (prevent temporal leakage)
- Metrics: RMSE, MAE, R², NASA PHM08 Score

---

## Slide 8: Model Comparison Results
- Table showing all three models across all metrics
- SVR achieves best NASA Score (8,462) with RMSE=12.76
- XGBoost: RMSE=13.03, NASA Score=9,619
- Random Forest: RMSE=13.49, NASA Score=10,464
- Visual: Bar chart comparison of NASA Scores

---

## Slide 9: NASA Scoring Function
- Asymmetric penalty: late predictions penalized 10x more than early
- Formula: S = Σ exp(e/10) - 1 (for e ≥ 0) + Σ exp(-e/13) - 1 (for e < 0)
- Why: Deploying a failed engine (late) is far more dangerous than early maintenance
- Visual: Scoring function curve showing asymmetric penalties

---

## Slide 10: Prediction Visualization
- Scatter plot: Predicted vs True RUL for all test engines
- Engine lifecycle plot with prediction overlay
- Feature importance: Top 10 sensors by model
- Sensor trend visualization for a sample engine

---

## Slide 11: Literature Comparison
- Table comparing 17 research papers
- Performance range: RMSE 9.2 (Transformer) to 15.2 (Linear)
- Our approach: RMSE 12.76 with traditional ML + feature engineering
- Key insight: Well-engineered features bridge the gap between ML and DL
- Interpretability advantage of traditional ML for aerospace safety

---

## Slide 12: Engineering Decisions
- Why RUL cap at 130? — Prevent learning spurious healthy-phase patterns
- Why sliding window? — Capture temporal degradation trends
- Why 3 models? — Diverse approaches for robust comparison
- Why NASA Score? — Domain-appropriate metric reflecting safety priorities
- All decisions backed by EDA evidence and literature

---

## Slide 13: System Architecture
- End-to-end pipeline: Data → Preprocessing → Features → Training → Evaluation
- Modular Python design: preprocessing, feature_engineering, models, visualization
- Saved artifacts: models (Joblib), scalers, feature columns
- Interactive dashboard: Streamlit with real-time prediction

---

## Slide 14: Dashboard Demo
- Live screenshot of Streamlit dashboard
- Engine selection and real-time RUL prediction
- Health status indicator (Healthy/Warning/Critical)
- Model comparison visualization
- Literature review tab

---

## Slide 15: Conclusions and Future Work
- Traditional ML with feature engineering achieves competitive RUL prediction
- SVR outperformed RF and XGBoost on NASA Score metric
- Feature engineering is as important as model architecture
- Future work: Deep learning integration, real-time deployment, multi-engine fleet analysis

---

## Slide 16: Q&A
- Thank you
- Questions welcome
