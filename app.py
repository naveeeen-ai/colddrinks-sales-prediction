import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_FEATURES = [
    'humidity',
    'temperature',
    'month',
    'dayofweek',
    'is_weekend',
    'temp_roll7',
    'hum_roll7',
    'sale_lag1',
    'sale_roll7',
]

@st.cache_resource
def load_model(model_path: Path):
    if not model_path.exists():
        return None
    return joblib.load(model_path)

def build_feature_row(
    for_date: datetime.date,
    humidity: float,
    temperature: float,
    yesterday_sales: float,
    week_avg_sales: float | None,
    week_avg_temperature: float | None,
    week_avg_humidity: float | None,
) -> pd.DataFrame:
    month = for_date.month
    dayofweek = for_date.weekday()
    is_weekend = 1 if dayofweek >= 5 else 0
    temp_roll7 = week_avg_temperature if week_avg_temperature is not None else temperature
    hum_roll7 = week_avg_humidity if week_avg_humidity is not None else humidity
    sale_roll7 = week_avg_sales if week_avg_sales is not None else yesterday_sales
    data = {
        'humidity': float(humidity),
        'temperature': float(temperature),
        'month': int(month),
        'dayofweek': int(dayofweek),
        'is_weekend': int(is_weekend),
        'temp_roll7': float(temp_roll7),
        'hum_roll7': float(hum_roll7),
        'sale_lag1': float(yesterday_sales),
        'sale_roll7': float(sale_roll7),
    }
    return pd.DataFrame([data], columns=MODEL_FEATURES)

def main():
    st.title('Cold Drinks Sales Predictor')
    st.caption('Uses the trained HistGradientBoosting model')

    models_dir = Path('.') / 'models'
    model_path = models_dir / 'hgbr_cold_drinks.joblib'
    model = load_model(model_path)

    if model is None:
        st.error(f'Model file not found at: {model_path}. Train and save the model first.')
        return

    today = datetime.date.today()
    col1, col2 = st.columns(2)
    with col1:
        for_date = st.date_input('Date', value=today)
        temperature = st.number_input('Temperature (°C)', value=30.0, step=0.1, format='%.1f')
        humidity = st.number_input('Humidity (%)', min_value=0.0, max_value=100.0, value=60.0, step=0.5, format='%.1f')
    with col2:
        yesterday_sales = st.number_input('Yesterday sales', min_value=0.0, value=60.0, step=1.0, format='%.0f')
        week_avg_sales = st.number_input('7-day average sales (optional)', min_value=0.0, value=float(60.0), step=1.0, format='%.0f')
        use_sales_avg = st.checkbox('Use 7-day average sales value', value=True)

    with st.expander('Advanced: rolling averages for weather inputs'):
        week_avg_temperature = st.number_input('7-day average temperature (optional)', value=float(temperature), step=0.1, format='%.1f')
        week_avg_humidity = st.number_input('7-day average humidity (optional)', min_value=0.0, max_value=100.0, value=float(humidity), step=0.5, format='%.1f')
        use_temp_hum_avg = st.checkbox('Use the 7-day weather averages', value=True)

    if st.button('Predict sales'):
        sales_avg_value = week_avg_sales if use_sales_avg else yesterday_sales
        temp_avg_value = week_avg_temperature if use_temp_hum_avg else temperature
        hum_avg_value = week_avg_humidity if use_temp_hum_avg else humidity

        X = build_feature_row(
            for_date=for_date,
            humidity=humidity,
            temperature=temperature,
            yesterday_sales=yesterday_sales,
            week_avg_sales=sales_avg_value,
            week_avg_temperature=temp_avg_value,
            week_avg_humidity=hum_avg_value,
        )
        try:
            prediction = float(model.predict(X)[0])
            st.success(f'Predicted sales: {prediction:.0f}')
            with st.expander('Feature values used'):
                st.dataframe(X)
        except Exception as e:
            st.exception(e)

if __name__ == '__main__':
    main()
