# Cold Drinks Sales - Data Cleaning, Modeling, and Streamlit App

## Overview
This project cleans a messy daily dataset of humidity, temperature, and cold-drink sales, builds a predictive model, and provides an interactive Streamlit app to forecast sales. It includes:
- `cold_drinks_cleaning_eda.ipynb`: cleaning and exploratory analysis
- `model_cold_drinks.ipynb`: feature engineering and model training (HistGradientBoostingRegressor)
- `app.py`: Streamlit app for predictions using the saved model

## Quick Start

### 1) Clone the repository
```bash
git clone https://github.com/naveeeen-ai/colddrinks-sales-prediction.git
cd jana
```

### 2) Create and activate a virtual environment (Windows PowerShell)
```bash
python -m venv venv
venv\Scripts\Activate.ps1
```

### 3) Install dependencies
```bash
pip install -r requirements.txt
```

### 4) Prepare data and model
Run the notebooks in this order using the venv kernel (Kernel → Change Kernel):
1. `cold_drinks_cleaning_eda.ipynb` → produces `cold_drinks_cleaned.csv`
2. `model_cold_drinks.ipynb` → trains and saves `models/hgbr_cold_drinks.joblib`

Alternatively, if you already have `cold_drinks_cleaned.csv` and the model file, you can skip notebook execution.

### 5) Launch the Streamlit app
```bash
streamlit run app.py
```
Then open the provided local URL in your browser.

## App Usage
- Select a date, enter temperature (°C), humidity (%), and yesterday's sales.
- Optionally provide 7-day averages for sales, temperature, and humidity.
- Click "Predict sales" to get the forecast and see the exact features used.

## Modeling Details
- Model: `HistGradientBoostingRegressor` with randomized hyperparameter search and time-series CV.
- Features: month, day of week, weekend flag, 7-day rolling averages for temp/humidity, and lagged/rolling sales.
- Evaluation: MAE, RMSE, R² on a time-based holdout split.

## Project Structure
```
.
├─ app.py
├─ requirements.txt
├─ cold_drinks_weather_less_dirty_1500.csv
├─ cold_drinks_cleaned.csv          # created by cleaning notebook
├─ models/                          # model artifacts (created by modeling notebook)
│  └─ hgbr_cold_drinks.joblib
├─ cold_drinks_cleaning_eda.ipynb
└─ model_cold_drinks.ipynb
```

## Notes
- The cleaning notebook normalizes units/symbols, handles ranges, converts to numeric, enforces plausible ranges, and imputes missing values with monthly medians followed by 7-day rolling medians.
- If you retrain, ensure the model artifact path remains `models/hgbr_cold_drinks.joblib` so the Streamlit app can load it.
