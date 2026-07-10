# Engineering Decisions for Predictive Maintenance System

## 1. Problem Formulation and Target Definition

The core objective of this system is to predict the Remaining Useful Life (RUL) of aircraft turbofan engines using sensor telemetry data. The dataset used is the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset, which provides multivariate time-series data for 21 sensors and 3 operational settings [1].

### 1.1 RUL Capping Strategy
During the exploratory data analysis (EDA) phase, it was observed that engines exhibit a stable, healthy phase before any significant degradation begins. The RUL values in the raw dataset extend far beyond the point where meaningful degradation signals are present in the sensor data. 

**Decision:** Cap the RUL target at 130 cycles. 
**Justification:** By capping the RUL, we treat all early cycles as having a constant RUL of 130. This prevents the machine learning models from attempting to learn spurious degradation patterns during the stable healthy phase, where sensor readings show little to no variance. This piecewise linear degradation model is a standard and highly effective practice in C-MAPSS literature [2] [3].

### 1.2 Sliding Window Approach
The raw dataset consists of sequential cycles for each engine. 

**Decision:** Implement a sliding window approach with a window size of 30 cycles.
**Justification:** Machine learning models, particularly Random Forests and XGBoost, do not inherently capture temporal dependencies when fed flat feature vectors. The sliding window approach flattens the last 30 cycles of sensor data into a single feature vector. This allows the model to understand the recent trend and trajectory of degradation, rather than just the instantaneous sensor readings at a single point in time [4].

## 2. Feature Selection and Engineering

### 2.1 Sensor Selection
The C-MAPSS dataset includes 21 sensors. However, not all sensors provide valuable information for predicting engine failure.

**Decision:** Remove sensors 1, 5, 10, 18, and 19 for all subsets. Additionally, remove sensor 6 and operational settings 1, 2, and 3 for single-condition subsets (FD001, FD003).
**Justification:** EDA revealed that these sensors exhibit zero or near-zero variance across all engine lifecycles. They do not carry any degradation signal and act as noise, which can confuse regression models [5]. Removing them reduces dimensionality and improves model performance.

### 2.2 Feature Engineering
To further enhance the model's ability to capture degradation trends, we engineered new features from the selected sensor data.

**Decision:** Generate Exponential Moving Average (EMA), Rolling Mean, Rolling Standard Deviation, and Delta (first-order difference) features for each selected sensor.
**Justification:** 
*   **EMA and Rolling Mean:** Smooth out sensor noise and highlight the underlying degradation trend over the sliding window [6].
*   **Rolling Standard Deviation:** Captures the increasing variability often seen in sensors as components wear out [6].
*   **Delta (Rate of Change):** Represents the speed of degradation, which is a critical predictor of imminent failure [7].
These engineered features transform the raw 15 sensor readings into a comprehensive 60-feature vector per window, significantly improving the models' predictive accuracy.

### 2.3 Normalization
**Decision:** Apply Z-score normalization (StandardScaler) to all features.
**Justification:** Support Vector Regression (SVR) is highly sensitive to the scale of input features. Even for tree-based models like Random Forest and XGBoost, normalization can speed up convergence and improve performance when using regularization techniques. The scalers are fit strictly on the training data to prevent data leakage into the validation and test sets.

## 3. Algorithm Selection and Justification

The project implements three distinct machine learning regression algorithms to predict RUL: Random Forest, XGBoost, and Support Vector Regression (SVR).

### 3.1 Random Forest (RF)
**Decision:** Use a Random Forest Regressor with 200 estimators and a max depth of 20.
**Justification:** Random Forest is an ensemble method that reduces overfitting by averaging the predictions of multiple decision trees. It is robust to outliers and requires minimal hyperparameter tuning [8]. It serves as an excellent baseline model and provides built-in feature importance metrics, which are crucial for interpretability in safety-critical aerospace applications.

### 3.2 XGBoost
**Decision:** Use XGBoost (Extreme Gradient Boosting) with 300 estimators and early stopping.
**Justification:** XGBoost is a highly optimized distributed gradient boosting library. It consistently outperforms standard Random Forests on structured data tasks by sequentially building trees that correct the errors of previous trees [9]. Its ability to handle complex non-linear relationships in sensor data makes it a strong candidate for RUL prediction. The early stopping mechanism prevents overfitting by halting training when validation performance ceases to improve.

### 3.3 Support Vector Regression (SVR)
**Decision:** Use SVR with a Radial Basis Function (RBF) kernel, regularized with C=100 and epsilon=0.1.
**Justification:** SVR maps input features into a high-dimensional space to find the optimal hyperplane for regression. The RBF kernel allows it to model complex, non-linear degradation patterns effectively [10]. While SVR can be computationally expensive for large datasets (hence the subsampling strategy employed), it often achieves high accuracy on smaller, well-engineered feature sets, as demonstrated in our evaluation metrics where it achieved the lowest NASA Score.

## 4. Evaluation Metrics

To accurately assess the models, we utilize standard regression metrics alongside a domain-specific scoring function.

**Decision:** Use Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), R² Score, and the NASA PHM08 Scoring Function.
**Justification:** 
*   **RMSE & MAE:** Provide standard measures of the average prediction error in cycles.
*   **R² Score:** Indicates how well the model explains the variance in the RUL.
*   **NASA Score:** This is the most critical metric for this project. It penalizes late predictions (overestimating RUL) ten times more severely than early predictions (underestimating RUL) [1]. In aerospace engineering, deploying an engine past its actual failure point (late prediction) poses a severe safety risk, whereas performing maintenance slightly earlier than necessary (early prediction) is merely an operational cost.

## References

[1] Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. IEEE International Conference on Prognostics and Health Management (PHM08).
[2] Wang, J., et al. (2023). Remaining Useful Life Prediction of Aircraft Turbofan Engine Based on Random Forest Feature Selection and Multi-Layer Perceptron. Applied Sciences.
[3] Zheng, S., et al. (2024). Prediction of the remaining useful lifetime of turbofan aircraft engines using machine learning: A comparative study. IEEE.
[4] Li, X., et al. (2018). Remaining useful life estimation using long short-term memory deep learning. IEEE International Conference on PHM.
[5] Yildirim, H., et al. (2025). Linear Methods for Predictive Maintenance: The Case of NASA C-MAPSS Datasets. Applied Sciences.
[6] Ozcan, O. (2025). Interpretable ensemble remaining useful life prediction enables dynamic maintenance scheduling for aircraft engines. Scientific Reports.
[7] Elsherif, A., et al. (2025). A deep learning-based prognostic approach for predicting turbofan engine degradation and remaining useful life. Scientific Reports.
[8] Asif, M., et al. (2022). A Deep Learning Model for Remaining Useful Life Prediction of Aircraft Turbofan Engine on C-MAPSS Dataset. IEEE Access.
[9] Sekar, V., et al. (2026). Machine learning based fault detection and classification for predictive maintenance. Aircraft Engineering and Aerospace Technology.
[10] Matuszczak, P., et al. (2021). Predictive modelling of turbofan engine components condition using machine and deep learning methods. Eksploatacja i Niezawodność.
