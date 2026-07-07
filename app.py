import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ============================================
# Page setup
# ============================================
st.set_page_config(page_title="Demand Forecasting System", layout="wide")
st.title("📊 Demand Forecasting System")
st.write("Predict next-day sales for any store using a trained Random Forest model.")

# ============================================
# Load model, features list, and data (cached so it only loads once)
# ============================================
@st.cache_resource
def load_model():
    model = joblib.load('demand_forecast_model.pkl')
    features = joblib.load('model_features.pkl')
    return model, features

@st.cache_data
def load_data():
    df = pd.read_csv('processed_data_sample.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    return df

model, features = load_model()
df = load_data()

# ============================================
# Sidebar: user picks a store
# ============================================
st.sidebar.header("Select Store")
store_list = sorted(df['Store'].unique())
selected_store = st.sidebar.selectbox("Store Number", store_list)

promo_running = st.sidebar.selectbox("Is a Promo running tomorrow?", ["No", "Yes"])
promo_value = 1 if promo_running == "Yes" else 0

# ============================================
# Get this store's recent history
# ============================================
store_data = df[df['Store'] == selected_store].sort_values('Date')

if store_data.empty:
    st.error("No data available for this store.")
    st.stop()

st.subheader(f"Recent Sales History — Store {selected_store}")
st.line_chart(store_data.set_index('Date')['Sales'])

# ============================================
# Build the input row for prediction using the store's latest known values
# ============================================
latest_row = store_data.iloc[-1].copy()
next_date = latest_row['Date'] + pd.Timedelta(days=1)

input_row = {
    'Store': selected_store,
    'DayOfWeek': next_date.dayofweek + 1,  # pandas Mon=0 -> match original Mon=1 encoding
    'Promo': promo_value,
    'StateHoliday': 0,
    'SchoolHoliday': latest_row['SchoolHoliday'],
    'StoreType': latest_row['StoreType'],
    'Assortment': latest_row['Assortment'],
    'CompetitionDistance': latest_row['CompetitionDistance'],
    'CompetitionOpenSinceMonth': latest_row['CompetitionOpenSinceMonth'],
    'CompetitionOpenSinceYear': latest_row['CompetitionOpenSinceYear'],
    'Promo2': latest_row['Promo2'],
    'Promo2SinceWeek': latest_row['Promo2SinceWeek'],
    'Promo2SinceYear': latest_row['Promo2SinceYear'],
    'PromoInterval': latest_row['PromoInterval'],
    'Year': next_date.year,
    'Month': next_date.month,
    'Day': next_date.day,
    'WeekOfYear': next_date.isocalendar()[1],
    'Sales_lag_1': latest_row['Sales'],
    'Sales_lag_7': store_data.iloc[-7]['Sales'] if len(store_data) >= 7 else latest_row['Sales'],
    'Sales_roll_mean_7': store_data['Sales'].tail(7).mean(),
    'Sales_roll_mean_30': store_data['Sales'].tail(30).mean(),
}

input_df = pd.DataFrame([input_row])[features]

# ============================================
# Predict
# ============================================
prediction = model.predict(input_df)[0]

st.subheader("Prediction")
col1, col2 = st.columns(2)
col1.metric("Predicted Sales for Next Day", f"{prediction:,.0f} units")
col2.metric("Date", next_date.strftime("%Y-%m-%d (%A)"))

st.caption("Model: Random Forest Regressor | Test MAPE: ~10-13% on holdout data")
