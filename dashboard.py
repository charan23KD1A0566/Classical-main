"""
Dashboard for Nifty 50  Market Prediction (Classical ML only)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
import warnings

from data_collector import collect_sample_data, get_market_summary
from feature_engineering import create_sample_features
from model_trainer import ModelTrainer
warnings.filterwarnings("ignore")

# ================================
# Sidebar
# ================================
st.sidebar.title("⚙️ Settings")

# Prediction Threshold
threshold = st.sidebar.slider("Prediction Threshold", -0.05, 0.05, 0.0, 0.01)

# Year selection for data
selected_year = st.sidebar.selectbox(
    "Select Year",
    options=[2019, 2020, 2021, 2022, 2023, 2024,2025],
    index=6
)

# Refresh button
if "refresh_counter" not in st.session_state:
    st.session_state.refresh_counter = 0

if st.sidebar.button("🔄 Refresh Data"):
    st.session_state.refresh_counter += 1

# ================================
# Title
# ================================
st.title("📈 Nifty 50 Market Predictor")
st.markdown("**(Classical Machine Learning Models)**")

# ================================
# Data Collection
# ================================
st.header("1️⃣ Data Collection")

@st.cache_data(show_spinner=True)
def load_data(year):
    # Update your collect_sample_data function to accept year if needed
    return collect_sample_data()

# Use refresh_counter to trigger re-run
data = load_data(selected_year)

if data is None or len(data) == 0:
    st.error("❌ Failed to collect data.")
    st.stop()

st.success(f"✅ Collected {len(data)} data points for {selected_year}")
st.write(f"Date Range: {data.index.min()} → {data.index.max()}")

fig = px.line(data, x=data.index, y="Close", title="Nifty 50 Closing Prices")
st.plotly_chart(fig, use_container_width=True)

# ================================
# Feature Engineering
# ================================
st.header("2️⃣ Feature Engineering")
features, feature_names = create_sample_features(data)

if features is None:
    st.error("❌ Failed to create features.")
    st.stop()

st.success(f"✅ Created {len(feature_names)} features")
st.write(f"Features: {', '.join(feature_names[:10])} ...")

# ================================
# Model Training
# ================================
st.header("3️⃣ Model Training")
trainer = ModelTrainer(data)
trainer.features = features
trainer.feature_names = feature_names

features_array, labels, feature_names = trainer.prepare_data(threshold=threshold)

st.write(f"Prepared dataset: {len(features_array)} samples, {len(feature_names)} features")
st.write(f"Label distribution: {np.sum(labels)} UP, {len(labels) - np.sum(labels)} DOWN")

results = trainer.train_models(features_array, labels)

if results:
    st.subheader("📊 Model Results")
    metrics_df = pd.DataFrame({
        model: result["metrics"] for model, result in results.items() if result
    }).T
    st.dataframe(metrics_df)

    # Best model
    best_model = max(
        results.items(),
        key=lambda x: x[1]["metrics"]["accuracy"] if x[1] else 0
    )
    st.success(f"🏆 Best Model: {best_model[0]} (Accuracy: {best_model[1]['metrics']['accuracy']:.3f})")

# ================================
# Prediction
# ================================
st.header("4️⃣ Latest Prediction")

# Pass threshold from sidebar
prediction_result = trainer.predict_latest(threshold=threshold)

if prediction_result:
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Prediction", prediction_result["prediction"])

    with col2:
        st.metric("Confidence", f"{prediction_result['confidence']:.1%}")

    st.write("📊 Probabilities:")
    st.write(prediction_result["probabilities"])

    st.caption(f"Model: {prediction_result['model']} | Threshold: {prediction_result['threshold']} | Timestamp: {prediction_result['timestamp']}")

else:
    st.warning("⚠️ No prediction available.")

# ================================
# Market Summary
# ================================
st.header("5️⃣ Market Summary")
market_summary = get_market_summary()
if market_summary:
    st.json(market_summary)

# ================================
# Footer
# ================================
st.markdown("---")
