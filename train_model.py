"""
train_model.py
---------------
Training pipeline for the Smart Traffic Flow Prediction System.

This script:
    1. Loads (or generates) the traffic dataset (traffic.csv)
    2. Cleans and preprocesses the data
    3. Performs feature engineering and categorical encoding
    4. Splits the data into training and test sets
    5. Scales numerical features
    6. Trains three regression models:
        - Linear Regression
        - Decision Tree Regressor
        - Random Forest Regressor
    7. Evaluates each model using MAE, MSE, RMSE, and R2 Score
    8. Selects the best-performing model based on R2 Score
    9. Saves the best model, the scaler, and the encoders to disk
       (model.pkl at the project root, plus copies in models/)

Run with:
    python train_model.py
"""

import os
import sys
import traceback

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from utils import (
    load_or_create_dataset,
    clean_data,
    engineer_features,
    encode_categoricals,
    evaluate_model,
    get_feature_columns,
    RANDOM_SEED,
)

DATA_PATH = "traffic.csv"
MODEL_PATH = "model.pkl"
MODELS_DIR = "models"
TARGET_COLUMN = "Traffic_Volume"


def print_section(title: str) -> None:
    """Pretty-print a section header to make console output readable."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    try:
        # ------------------------------------------------------------
        # 1. Load / Generate Dataset
        # ------------------------------------------------------------
        print_section("STEP 1: Loading Dataset")
        df = load_or_create_dataset(DATA_PATH, n_rows=5000)
        print(f"Dataset loaded with shape: {df.shape}")

        # ------------------------------------------------------------
        # 2. Clean Data
        # ------------------------------------------------------------
        print_section("STEP 2: Cleaning Data")
        rows_before = len(df)
        df = clean_data(df)
        print(f"Removed {rows_before - len(df)} duplicate/invalid rows.")
        print(f"Shape after cleaning: {df.shape}")

        if df.empty:
            raise ValueError("Dataset is empty after cleaning. Cannot proceed with training.")

        # ------------------------------------------------------------
        # 3. Feature Engineering
        # ------------------------------------------------------------
        print_section("STEP 3: Feature Engineering")
        df = engineer_features(df)
        print("Added engineered features: Is_Weekend, Is_Rush_Hour, Hour_Sin, Hour_Cos")

        # ------------------------------------------------------------
        # 4. Encode Categorical Variables
        # ------------------------------------------------------------
        print_section("STEP 4: Encoding Categorical Variables")
        df, encoders = encode_categoricals(df, fit=True)
        print(f"Encoded columns: Day_Encoded, Weather_Encoded, Holiday_Encoded")

        # ------------------------------------------------------------
        # 5. Train / Test Split
        # ------------------------------------------------------------
        print_section("STEP 5: Train/Test Split")
        feature_cols = get_feature_columns()

        missing_cols = [c for c in feature_cols + [TARGET_COLUMN] if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns after preprocessing: {missing_cols}")

        X = df[feature_cols]
        y = df[TARGET_COLUMN]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_SEED
        )
        print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

        # ------------------------------------------------------------
        # 6. Feature Scaling
        # ------------------------------------------------------------
        print_section("STEP 6: Feature Scaling")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        print("Applied StandardScaler to numeric feature matrix.")

        # ------------------------------------------------------------
        # 7. Train & Evaluate Models
        # ------------------------------------------------------------
        print_section("STEP 7: Training Models")

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree Regressor": DecisionTreeRegressor(
                random_state=RANDOM_SEED, max_depth=12, min_samples_leaf=5
            ),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=200, random_state=RANDOM_SEED, max_depth=15,
                min_samples_leaf=3, n_jobs=-1
            ),
        }

        results = {}
        trained_models = {}

        for name, model in models.items():
            print(f"\nTraining: {name} ...")
            # Tree-based models don't strictly need scaled features, but using
            # the scaled versions consistently keeps the pipeline uniform and
            # makes model swapping trivial without changing the app code.
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            metrics = evaluate_model(y_test, preds)
            results[name] = metrics
            trained_models[name] = model

            print(f"  MAE  : {metrics['MAE']:.3f}")
            print(f"  MSE  : {metrics['MSE']:.3f}")
            print(f"  RMSE : {metrics['RMSE']:.3f}")
            print(f"  R2   : {metrics['R2']:.4f}")

        # ------------------------------------------------------------
        # 8. Select Best Model
        # ------------------------------------------------------------
        print_section("STEP 8: Model Comparison Summary")

        results_df = pd.DataFrame(results).T
        results_df = results_df.sort_values(by="R2", ascending=False)
        print(results_df.to_string(float_format=lambda x: f"{x:.4f}"))

        best_model_name = results_df.index[0]
        best_model = trained_models[best_model_name]
        best_metrics = results[best_model_name]

        print(f"\nBest model selected: {best_model_name} (R2 = {best_metrics['R2']:.4f})")

        # ------------------------------------------------------------
        # 9. Persist Model Artifacts
        # ------------------------------------------------------------
        print_section("STEP 9: Saving Model Artifacts")

        os.makedirs(MODELS_DIR, exist_ok=True)

        artifact = {
            "model": best_model,
            "model_name": best_model_name,
            "scaler": scaler,
            "encoders": encoders,
            "feature_columns": feature_cols,
            "metrics": best_metrics,
            "all_results": results,
        }

        joblib.dump(artifact, MODEL_PATH)
        print(f"Saved best model artifact to: {MODEL_PATH}")

        # Also save a timestamped/backup copy inside models/ for versioning
        backup_path = os.path.join(MODELS_DIR, "model.pkl")
        joblib.dump(artifact, backup_path)
        print(f"Saved backup copy to: {backup_path}")

        # Save the cleaned + engineered dataset as well (useful for the app's
        # visualizations without recomputing feature engineering each time).
        processed_path = os.path.join(MODELS_DIR, "processed_data.csv")
        df.to_csv(processed_path, index=False)
        print(f"Saved processed dataset to: {processed_path}")

        print_section("TRAINING COMPLETE")
        print(f"Best Model : {best_model_name}")
        print(f"R2 Score   : {best_metrics['R2']:.4f}")
        print(f"RMSE       : {best_metrics['RMSE']:.3f}")
        print("You can now run the Streamlit app with: streamlit run app.py")

    except Exception as exc:
        print("\n" + "!" * 70)
        print("ERROR: Training pipeline failed.")
        print(f"Reason: {exc}")
        traceback.print_exc()
        print("!" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
