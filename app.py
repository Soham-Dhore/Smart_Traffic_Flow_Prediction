import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from utils import (
    load_or_create_dataset,
    clean_data,
    engineer_features,
    encode_categoricals,
    get_feature_columns,
    DAYS_OF_WEEK,
    WEATHER_CONDITIONS,
    HOLIDAY_OPTIONS,
)

# --------------------------------------------------------------------------
# Page Configuration
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="Smart Traffic Flow Prediction",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "model.pkl"
DATA_PATH = "traffic.csv"

sns.set_style("whitegrid")


# --------------------------------------------------------------------------
# Cached Loaders
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading trained model...")
def load_model_artifact(path: str):
    """
    Load the trained model artifact (model + scaler + encoders + metadata)
    from disk. Cached so it is only loaded once per session.
    """
    if not os.path.exists(path):
        return None
    try:
        artifact = joblib.load(path)
        return artifact
    except Exception as exc:
        st.error(f"Failed to load model artifact: {exc}")
        return None


@st.cache_data(show_spinner="Loading and preparing dataset...")
def load_prepared_dataset(csv_path: str):
    """
    Load the raw dataset, clean it, and engineer features for use in the
    dashboard's visualizations. Cached to avoid recomputation on every
    interaction.
    """
    df = load_or_create_dataset(csv_path, n_rows=5000)
    df = clean_data(df)
    df = engineer_features(df)
    return df


# --------------------------------------------------------------------------
# Prediction Helper
# --------------------------------------------------------------------------

def predict_traffic_volume(artifact: dict, hour: int, day: str, weather: str,
                            temperature: float, holiday: str) -> float:
    """
    Build a single-row feature dataframe from user inputs, apply the same
    preprocessing pipeline used during training, and return the model's
    predicted traffic volume.
    """
    input_df = pd.DataFrame([{
        "Hour": hour,
        "Day": day,
        "Weather": weather,
        "Temperature": temperature,
        "Holiday": holiday,
    }])

    input_df = engineer_features(input_df)
    input_df, _ = encode_categoricals(input_df, encoders=artifact["encoders"], fit=False)

    feature_cols = artifact["feature_columns"]
    X = input_df[feature_cols]

    X_scaled = artifact["scaler"].transform(X)
    prediction = artifact["model"].predict(X_scaled)[0]

    return max(0.0, float(prediction))


# --------------------------------------------------------------------------
# Sidebar - User Inputs
# --------------------------------------------------------------------------

def render_sidebar():
    """Render sidebar widgets and return the selected input values."""
    st.sidebar.title("🚦 Traffic Predictor")
    st.sidebar.markdown("Configure the conditions below and click **Predict** "
                         "to estimate traffic volume.")

    st.sidebar.header("Input Parameters")

    hour = st.sidebar.slider("Hour of Day", min_value=0, max_value=23, value=8, step=1,
                              help="0 = Midnight, 12 = Noon, 23 = 11 PM")

    day = st.sidebar.selectbox("Day of Week", options=DAYS_OF_WEEK, index=0)

    weather = st.sidebar.selectbox("Weather Condition", options=WEATHER_CONDITIONS, index=0)

    temperature = st.sidebar.slider("Temperature (°C)", min_value=-5.0, max_value=45.0,
                                     value=22.0, step=0.5)

    holiday = st.sidebar.selectbox("Is it a Holiday?", options=HOLIDAY_OPTIONS, index=1)

    predict_clicked = st.sidebar.button("🔮 Predict Traffic Volume", use_container_width=True)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Built with Streamlit • scikit-learn • Pandas\n\n"
        "Smart Traffic Flow Prediction System"
    )

    return hour, day, weather, temperature, holiday, predict_clicked


# --------------------------------------------------------------------------
# Visualization Functions
# --------------------------------------------------------------------------

def plot_traffic_by_hour(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    hourly_avg = df.groupby("Hour")["Traffic_Volume"].mean().reset_index()
    sns.lineplot(data=hourly_avg, x="Hour", y="Traffic_Volume", marker="o",
                 color="#e63946", ax=ax)
    ax.set_title("Average Traffic Volume by Hour")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Avg. Traffic Volume")
    fig.tight_layout()
    return fig


def plot_traffic_by_day(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    day_order = DAYS_OF_WEEK
    day_avg = (df.groupby("Day")["Traffic_Volume"].mean()
               .reindex(day_order).reset_index())
    sns.barplot(data=day_avg, x="Day", y="Traffic_Volume", palette="viridis", ax=ax)
    ax.set_title("Average Traffic Volume by Day of Week")
    ax.set_xlabel("Day")
    ax.set_ylabel("Avg. Traffic Volume")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


def plot_weather_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    weather_counts = df["Weather"].value_counts()
    ax.pie(weather_counts.values, labels=weather_counts.index, autopct="%1.1f%%",
           colors=sns.color_palette("Set2", len(weather_counts)))
    ax.set_title("Weather Condition Distribution")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 5))
    numeric_cols = ["Hour", "Temperature", "Traffic_Volume", "Is_Weekend",
                     "Is_Rush_Hour", "Hour_Sin", "Hour_Cos"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, cbar=True)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    return fig


def plot_feature_importance(artifact: dict):
    model = artifact["model"]
    feature_cols = artifact["feature_columns"]

    if not hasattr(model, "feature_importances_"):
        return None

    importances = model.feature_importances_
    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importances
    }).sort_values(by="Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="#457b9d")
    ax.set_title(f"Feature Importance ({artifact['model_name']})")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Main App
# --------------------------------------------------------------------------

def main():
    st.title("🚦 Smart Traffic Flow Prediction System")
    st.markdown(
        "Predict expected traffic volume based on time, day, weather, "
        "temperature, and holiday status using a trained machine learning model."
    )

    artifact = load_model_artifact(MODEL_PATH)

    if artifact is None:
        st.error(
            "⚠️ No trained model found. Please run `python train_model.py` "
            "first to train and save the model before launching this app."
        )
        st.stop()

    try:
        df = load_prepared_dataset(DATA_PATH)
    except Exception as exc:
        st.error(f"⚠️ Failed to load dataset: {exc}")
        st.stop()

    hour, day, weather, temperature, holiday, predict_clicked = render_sidebar()

    # ---------------------------------------------------------------
    # Prediction Section
    # ---------------------------------------------------------------
    st.header("Prediction")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Selected Conditions")
        st.write(f"**Hour:** {hour}:00")
        st.write(f"**Day:** {day}")
        st.write(f"**Weather:** {weather}")
        st.write(f"**Temperature:** {temperature} °C")
        st.write(f"**Holiday:** {holiday}")

    with col2:
        st.subheader("Predicted Traffic Volume")
        if predict_clicked:
            try:
                prediction = predict_traffic_volume(
                    artifact, hour, day, weather, temperature, holiday
                )
                st.metric(label="Estimated Vehicles / Hour", value=f"{prediction:,.0f}")

                if prediction > 1000:
                    st.warning("🚨 Heavy traffic expected. Consider alternate routes.")
                elif prediction > 500:
                    st.info("🚗 Moderate traffic expected.")
                else:
                    st.success("✅ Light traffic expected.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        else:
            st.write("Adjust the parameters in the sidebar and click "
                     "**Predict Traffic Volume** to see the estimate here.")

    st.markdown("---")

    # ---------------------------------------------------------------
    # Model Performance Section
    # ---------------------------------------------------------------
    st.header("Model Information")
    metrics = artifact.get("metrics", {})
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Model", artifact.get("model_name", "N/A"))
    m2.metric("MAE", f"{metrics.get('MAE', 0):.2f}")
    m3.metric("MSE", f"{metrics.get('MSE', 0):.2f}")
    m4.metric("RMSE", f"{metrics.get('RMSE', 0):.2f}")
    m5.metric("R² Score", f"{metrics.get('R2', 0):.4f}")

    st.markdown("---")

    # ---------------------------------------------------------------
    # Visualizations Section
    # ---------------------------------------------------------------
    st.header("Data Visualizations")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Traffic by Hour", "Traffic by Day", "Weather Distribution",
        "Correlation Heatmap", "Feature Importance"
    ])

    with tab1:
        st.pyplot(plot_traffic_by_hour(df))

    with tab2:
        st.pyplot(plot_traffic_by_day(df))

    with tab3:
        st.pyplot(plot_weather_distribution(df))

    with tab4:
        st.pyplot(plot_correlation_heatmap(df))

    with tab5:
        fig = plot_feature_importance(artifact)
        if fig is not None:
            st.pyplot(fig)
        else:
            st.info(
                f"The current best model ({artifact.get('model_name', 'N/A')}) "
                "does not support feature importance visualization "
                "(this is available for tree-based models)."
            )

    st.markdown("---")
    st.caption("Smart Traffic Flow Prediction System")


if __name__ == "__main__":
    main()
