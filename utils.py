import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"]

WEATHER_CONDITIONS = ["Clear", "Rain", "Fog", "Snow", "Cloudy"]

HOLIDAY_OPTIONS = ["Yes", "No"]

RANDOM_SEED = 42


# --------------------------------------------------------------------------
# Dataset Generation
# --------------------------------------------------------------------------

def generate_synthetic_dataset(n_rows: int = 5000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a realistic synthetic traffic dataset.

    The traffic volume is modeled as a function of hour-of-day (rush hour
    peaks), day of week (weekday vs weekend), weather conditions,
    temperature, and holiday status, plus random noise. This produces a
    dataset with genuine, learnable patterns rather than pure randomness.

    Parameters
    ----------
    n_rows : int
        Number of rows to generate (default 5000).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Generated traffic dataset with columns:
        Hour, Day, Weather, Temperature, Holiday, Traffic_Volume
    """
    rng = np.random.default_rng(seed)

    hours = rng.integers(0, 24, size=n_rows)
    days = rng.choice(DAYS_OF_WEEK, size=n_rows)
    weather = rng.choice(
        WEATHER_CONDITIONS, size=n_rows, p=[0.45, 0.20, 0.10, 0.05, 0.20]
    )
    # Temperature roughly follows a seasonal-ish normal distribution (Celsius)
    temperature = np.round(rng.normal(loc=22, scale=8, size=n_rows), 1)
    temperature = np.clip(temperature, -5, 45)

    holiday = rng.choice(HOLIDAY_OPTIONS, size=n_rows, p=[0.08, 0.92])

    traffic_volume = np.zeros(n_rows)

    for i in range(n_rows):
        hour = hours[i]
        day = days[i]
        w = weather[i]
        temp = temperature[i]
        hol = holiday[i]

        # Base volume
        base = 300

        # Rush hour peaks (morning 7-10, evening 16-19)
        if hour in (7, 8, 9):
            base += 900
        elif hour in (16, 17, 18):
            base += 1000
        elif hour in (10, 11, 12, 13, 14, 15):
            base += 400
        elif hour in (19, 20, 21):
            base += 300
        else:
            base += 50  # late night / early morning

        # Weekend traffic is generally lighter
        if day in ("Saturday", "Sunday"):
            base *= 0.65

        # Holidays reduce commuter traffic
        if hol == "Yes":
            base *= 0.55

        # Weather impact
        weather_factor = {
            "Clear": 1.0,
            "Cloudy": 0.97,
            "Rain": 0.80,
            "Fog": 0.70,
            "Snow": 0.55,
        }[w]
        base *= weather_factor

        # Extreme temperatures slightly reduce traffic (people stay home)
        if temp < 0 or temp > 38:
            base *= 0.85

        # Add random noise
        noise = rng.normal(0, 60)
        traffic_volume[i] = max(0, base + noise)

    df = pd.DataFrame({
        "Hour": hours,
        "Day": days,
        "Weather": weather,
        "Temperature": temperature,
        "Holiday": holiday,
        "Traffic_Volume": np.round(traffic_volume).astype(int)
    })

    return df


def load_or_create_dataset(csv_path: str = "traffic.csv", n_rows: int = 5000) -> pd.DataFrame:
    """
    Load the dataset from `csv_path` if it exists; otherwise generate a
    synthetic dataset and save it to that path.

    Parameters
    ----------
    csv_path : str
        Path to the traffic CSV file.
    n_rows : int
        Number of rows to generate if the dataset does not exist.

    Returns
    -------
    pd.DataFrame
        The loaded or newly generated dataset.
    """
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            if df.empty:
                raise ValueError("traffic.csv is empty.")
            return df
        except Exception as exc:
            print(f"Warning: could not read '{csv_path}' ({exc}). "
                  f"Generating a new synthetic dataset instead.")

    df = generate_synthetic_dataset(n_rows=n_rows)
    df.to_csv(csv_path, index=False)
    return df


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw traffic dataframe:
        - Drop exact duplicate rows
        - Handle missing values (numeric -> median, categorical -> mode)
        - Enforce sane value ranges for Hour and Temperature

    Parameters
    ----------
    df : pd.DataFrame
        Raw input dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Handle missing values
    numeric_cols = ["Hour", "Temperature", "Traffic_Volume"]
    categorical_cols = ["Day", "Weather", "Holiday"]

    for col in numeric_cols:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)

    # Enforce valid ranges
    if "Hour" in df.columns:
        df = df[(df["Hour"] >= 0) & (df["Hour"] <= 23)]

    # Reset index after filtering
    df = df.reset_index(drop=True)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features that help the models capture non-linear
    traffic patterns:
        - Is_Weekend        : 1 if Saturday/Sunday else 0
        - Is_Rush_Hour      : 1 if Hour falls within typical rush-hour bands
        - Hour_Sin/Hour_Cos : cyclical encoding of the hour of day

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe containing at least 'Day' and 'Hour' columns.

    Returns
    -------
    pd.DataFrame
        Dataframe with additional engineered feature columns.
    """
    df = df.copy()

    df["Is_Weekend"] = df["Day"].isin(["Saturday", "Sunday"]).astype(int)
    df["Is_Rush_Hour"] = df["Hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)

    # Cyclical encoding of hour (captures the fact that hour 23 is close to hour 0)
    df["Hour_Sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_Cos"] = np.cos(2 * np.pi * df["Hour"] / 24)

    return df


def encode_categoricals(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    """
    Encode categorical columns (Day, Weather, Holiday) using label encoding
    with a consistent, predefined category ordering. This avoids relying on
    scikit-learn's LabelEncoder state and makes it trivial to reuse the same
    mapping both at training time and at inference time inside the
    Streamlit app.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe containing the categorical columns to encode.
    encoders : dict, optional
        Existing mapping dictionaries to reuse (for inference). If None and
        fit=True, new mappings are created from the data.
    fit : bool
        If True, build mappings from the unique values present. If False,
        `encoders` must be provided.

    Returns
    -------
    (pd.DataFrame, dict)
        The dataframe with encoded columns and the mapping dictionaries.
    """
    df = df.copy()

    categorical_cols = {
        "Day": DAYS_OF_WEEK,
        "Weather": WEATHER_CONDITIONS,
        "Holiday": HOLIDAY_OPTIONS,
    }

    if encoders is None:
        encoders = {}

    for col, default_order in categorical_cols.items():
        if col not in df.columns:
            continue

        if fit:
            # Build mapping using the canonical order defined above so that
            # the same category always maps to the same integer, whether it
            # appears during training or during a later prediction.
            mapping = {val: idx for idx, val in enumerate(default_order)}
            encoders[col] = mapping
        else:
            mapping = encoders.get(col, {val: idx for idx, val in enumerate(default_order)})

        # Map values; unseen categories fall back to -1
        df[col + "_Encoded"] = df[col].map(mapping).fillna(-1).astype(int)

    return df, encoders


# --------------------------------------------------------------------------
# Model Evaluation
# --------------------------------------------------------------------------

def evaluate_model(y_true, y_pred) -> dict:
    """
    Compute standard regression evaluation metrics.

    Parameters
    ----------
    y_true : array-like
        Ground truth target values.
    y_pred : array-like
        Predicted target values.

    Returns
    -------
    dict
        Dictionary containing MAE, MSE, RMSE, and R2 score.
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


def get_feature_columns() -> list:
    """
    Central definition of the feature columns used to train and to run
    inference with the model. Keeping this in one place guarantees that
    `train_model.py` and `app.py` always agree on feature order.
    """
    return [
        "Hour",
        "Temperature",
        "Day_Encoded",
        "Weather_Encoded",
        "Holiday_Encoded",
        "Is_Weekend",
        "Is_Rush_Hour",
        "Hour_Sin",
        "Hour_Cos",
    ]
