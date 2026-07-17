# 🚦 Smart Traffic Flow Prediction System

A complete, end-to-end data science project that predicts urban **traffic volume**
based on the hour of day, day of the week, weather conditions, temperature, and
holiday status. The project includes data preprocessing, feature engineering,
model training with comparison across three regression algorithms, and an
interactive **Streamlit** dashboard for real-time predictions and visual
analytics.

---

## 📌 Project Overview

Traffic congestion is a major challenge for cities worldwide. This project
builds a machine learning pipeline that learns historical traffic patterns and
predicts expected traffic volume for a given set of conditions — helping
commuters, city planners, and traffic management systems anticipate congestion
before it happens.

The system:
- Generates/loads a realistic traffic dataset (`traffic.csv`)
- Cleans and preprocesses the data
- Engineers meaningful features (rush hour flags, cyclical hour encoding, weekend flag)
- Trains and compares **Linear Regression**, **Decision Tree**, and **Random Forest** regressors
- Automatically selects and saves the best-performing model
- Serves predictions through a polished, interactive Streamlit web app

---

## ✨ Features

- 📊 **Interactive dashboard** with sidebar-based prediction inputs
- 🔮 **Real-time traffic volume prediction** with a single click
- 📈 **Five built-in visualizations**: traffic by hour, traffic by day, weather
  distribution, correlation heatmap, and feature importance
- 🤖 **Automated model comparison** (MAE, MSE, RMSE, R²) with best-model selection
- 🧹 **Robust preprocessing pipeline**: missing value handling, duplicate removal,
  categorical encoding, feature scaling
- 🗂️ Clean, modular, PEP 8–compliant codebase, ready to extend
- 📓 Jupyter notebook for exploratory data analysis (EDA)

---

## 🛠️ Technologies Used

| Category            | Tools                                   |
|---------------------|------------------------------------------|
| Language            | Python 3.12                             |
| Data Handling       | Pandas, NumPy                           |
| Machine Learning    | Scikit-learn                            |
| Visualization       | Matplotlib, Seaborn                     |
| Web App / Dashboard | Streamlit                               |
| Model Persistence   | Joblib                                  |

---

## 📁 Folder Structure

```
Smart_Traffic_Flow_Prediction/
│── app.py                 # Streamlit web application (dashboard)
│── train_model.py         # Model training & evaluation pipeline
│── utils.py                # Shared preprocessing / feature engineering helpers
│── traffic.csv             # Traffic dataset (5,000+ rows)
│── model.pkl                # Serialized best model + scaler + encoders
│── requirements.txt        # Python dependencies
│── README.md                # Project documentation (this file)
│── .gitignore
│── LICENSE
│── notebooks/
│   └── EDA.ipynb            # Exploratory data analysis notebook
│── images/                  # Chart screenshots used in this README
│── models/                   # Backup model artifact + processed dataset
```

---

## ⚙️ Installation Steps

> Requires **Python 3.12** (3.9+ should also work).

1. **Clone or extract the project**

   ```bash
   cd Smart_Traffic_Flow_Prediction
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**

   Windows:
   ```bash
   venv\Scripts\activate
   ```

   macOS / Linux:
   ```bash
   source venv/bin/activate
   ```

4. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ How to Run

1. **Train the model** (generates `traffic.csv` if missing, trains all three
   models, and saves the best one to `model.pkl`):

   ```bash
   python train_model.py
   ```

2. **Launch the Streamlit dashboard**:

   ```bash
   streamlit run app.py
   ```

3. Open the URL shown in the terminal (typically `http://localhost:8501`) in
   your browser.

---

## 🗃️ Dataset Description

`traffic.csv` contains **5,000 rows** of synthetically generated but
realistically patterned traffic data (rush-hour peaks, weekend dips, weather
impact, and holiday effects are all modeled), with the following columns:

| Column           | Type        | Description                                      |
|------------------|-------------|---------------------------------------------------|
| `Hour`           | Integer     | Hour of day (0–23)                                |
| `Day`            | Categorical | Day of the week (Monday–Sunday)                   |
| `Weather`        | Categorical | Clear, Rain, Fog, Snow, or Cloudy                  |
| `Temperature`    | Float       | Temperature in °C                                  |
| `Holiday`        | Categorical | Yes / No                                           |
| `Traffic_Volume` | Integer     | Target variable — estimated vehicles per hour      |

If `traffic.csv` is deleted, `train_model.py` (via `utils.py`) will
automatically regenerate a fresh 5,000-row dataset before training.

---

## 📊 Model Performance

Three regression models were trained and evaluated on a held-out 20% test
split (4,000 train / 1,000 test rows):

| Model                     | MAE     | MSE       | RMSE    | R² Score |
|---------------------------|---------|-----------|---------|----------|
| Linear Regression         | 101.93  | 16,983.11 | 130.32  | 0.8387   |
| Decision Tree Regressor   | 53.82   | 4,639.72  | 68.12   | 0.9559   |
| **Random Forest Regressor** | **50.52** | **4,067.25** | **63.78** | **0.9614** |

✅ **Best Model Selected: Random Forest Regressor** (highest R², lowest error
across all metrics) — automatically saved as `model.pkl`.

> Exact metrics may vary slightly between runs if you delete `traffic.csv` and
> let the pipeline regenerate a new random dataset.

---

## 🖼️ Screenshots

**Average Traffic Volume by Hour**

![Traffic by Hour](images/traffic_by_hour.png)

**Average Traffic Volume by Day of Week**

![Traffic by Day](images/traffic_by_day.png)

**Weather Condition Distribution**

![Weather Distribution](images/weather_distribution.png)

**Feature Correlation Heatmap**

![Correlation Heatmap](images/correlation_heatmap.png)

**Feature Importance (Random Forest)**

![Feature Importance](images/feature_importance.png)

---

## 🚀 Future Improvements

- Incorporate real-world traffic sensor / GPS datasets (e.g., city open-data portals)
- Add time-series models (ARIMA, Prophet, LSTM) to capture longer-term trends
- Include additional features: public events, road closures, accident reports
- Deploy the Streamlit app to Streamlit Community Cloud / Docker / AWS
- Add hyperparameter tuning (GridSearchCV / Optuna) for further model improvement
- Add unit tests and CI/CD pipeline for production readiness

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE)
file for details.

---

*Built as a portfolio-ready data science project demonstrating end-to-end ML
workflow: data generation, preprocessing, model comparison, and deployment via
an interactive web dashboard.*
