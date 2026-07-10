import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px

warnings.filterwarnings("ignore")

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(
    page_title="HAL AI Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------
# PROJECT PATHS
# ------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")
VIZ_DIR = os.path.join(PROJECT_ROOT, "visualizations")

# ------------------------------
# LOAD YOUR MODULES
# ------------------------------
from src.prediction import (
    predict_rul,
    classify_risk,
    get_maintenance_recommendation,
)

# ------------------------------
# NASA DATASET OPTIONS
# ------------------------------
SUBSETS = {
    "FD001": "Single Condition • Single Fault",
    "FD002": "Multiple Conditions • Single Fault",
    "FD003": "Single Condition • Dual Fault",
    "FD004": "Multiple Conditions • Dual Fault",
}

# ------------------------------
# CUSTOM CSS
# ------------------------------
st.markdown("""
<style>

.main-title{
font-size:42px;
font-weight:bold;
color:white;
}

.sub-title{
font-size:18px;
color:#D0D7E2;
}

.metric-card{
background:#0D2137;
padding:20px;
border-radius:15px;
border-left:5px solid #00B4D8;
}

div[data-testid="stMetric"]{
background:#102B46;
padding:15px;
border-radius:12px;
}

.block-container{
padding-top:1rem;
}

</style>
""",unsafe_allow_html=True)

# ------------------------------
# HEADER
# ------------------------------
st.markdown("""
<div style="
background:linear-gradient(90deg,#071A2F,#123B63,#071A2F);
padding:30px;
border-radius:15px">

<h1 class="main-title">
✈ HAL AI Predictive Maintenance
</h1>

<p class="sub-title">
NASA C-MAPSS Turbofan Engine Remaining Useful Life Prediction
</p>

</div>
""",unsafe_allow_html=True)

# ------------------------------
# SIDEBAR
# ------------------------------

st.sidebar.title("⚙ Control Panel")

dataset = st.sidebar.selectbox(
    "Select Dataset",
    list(SUBSETS.keys()),
    format_func=lambda x:f"{x} - {SUBSETS[x]}"
)

model_name = st.sidebar.selectbox(
    "Prediction Model",
    [
        "Random Forest",
        "XGBoost",
        "SVR"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
"""
Developed during HAL Internship

Dataset :
NASA C-MAPSS

Models :
• Random Forest
• XGBoost
• SVR
"""
)

# ------------------------------
# DATA LOADER
# ------------------------------

@st.cache_data
def load_dataset(subset):

    train_path=os.path.join(DATA_DIR,f"train_{subset}.txt")
    test_path=os.path.join(DATA_DIR,f"test_{subset}.txt")
    rul_path=os.path.join(DATA_DIR,f"RUL_{subset}.txt")

    columns=[
        "unit_number",
        "time_cycles",
        "op1","op2","op3"
    ]

    for i in range(1,22):
        columns.append(f"sensor_{i}")

    train=pd.read_csv(
        train_path,
        sep=r"\s+",
        header=None,
        names=columns
    )

    test=pd.read_csv(
        test_path,
        sep=r"\s+",
        header=None,
        names=columns
    )

    rul=pd.read_csv(
        rul_path,
        header=None,
        names=["RUL"]
    )

    return train,test,rul

train_df,test_df,rul_df=load_dataset(dataset)

# ------------------------------
# QUICK METRICS
# ------------------------------

c1,c2,c3,c4=st.columns(4)

c1.metric(
"Training Engines",
train_df.unit_number.nunique()
)

c2.metric(
"Testing Engines",
test_df.unit_number.nunique()
)

c3.metric(
"Training Records",
f"{len(train_df):,}"
)

c4.metric(
"Sensors",
21
)

st.divider()

# ------------------------------
# MAIN TABS
# ------------------------------

tab1,tab2,tab3,tab4,tab5,tab6=st.tabs([
"📊 Overview",
"📈 Sensor Analysis",
"🤖 Prediction",
"📉 Model Comparison",
"🏗 Architecture",
"📚 Literature"
])