import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model, scaler, dan label encoder
rf_model = joblib.load("random_forest_model.pkl")
scaler = joblib.load("random_forest_scaler.pkl")
label_encoder = joblib.load("random_forest_label_encoder.pkl")
model_columns = joblib.load("model_columns_rf.pkl")


# Judul aplikasi
st.title("Dashboard Prediksi Jenis Kanker")

# Input pengguna
st.header("Masukkan Data Pasien:")

smoking_status = st.selectbox("Status Merokok", ['Never', 'Former', 'Current'])
cigarettes_per_day = st.slider("Jumlah Rokok per Hari", 0, 60, 10)
years_smoking = st.slider("Jumlah Tahun Merokok", 0, 50, 5)
secondhand_smoke = st.selectbox("Terpapar Asap Rokok Orang Lain?", ['No', 'Yes'])
alcohol = st.selectbox("Konsumsi Alkohol?", ['No', 'Yes'])
bmi = st.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=50.0, value=22.5)
activity_level = st.selectbox("Aktivitas Fisik", ['Low', 'Medium', 'High'])
diet_quality = st.selectbox("Kualitas Diet", ['Poor', 'Moderate', 'Good'])
air_pollution = st.selectbox("Paparan Polusi Udara?", ['Low', 'Moderate', 'High'])
occupational_hazard = st.selectbox("Pekerjaan Terpapar Radiasi", ['No', 'Yes'])

# Proses input menjadi DataFrame
input_dict = {
    'Smoking_Status': smoking_status,
    'Cigarettes_Per_Day': cigarettes_per_day,
    'Years_Smoking': years_smoking,
    'Exposure_to_Secondhand_Smoke': secondhand_smoke,
    'Alcohol_Consumption': alcohol,
    'BMI': bmi,
    'Physical_Activity_Level': activity_level,
    'Diet_Quality': diet_quality,
    'Air_Pollution_Exposure': air_pollution,
    'Occupational_Hazard_Exposure': occupational_hazard
}
input_df = pd.DataFrame([input_dict])

# One-hot encoding (harus sesuai urutan training)
categorical_cols = [
    'Smoking_Status', 'Physical_Activity_Level', 'Diet_Quality',
    'Exposure_to_Secondhand_Smoke', 'Alcohol_Consumption',
    'Air_Pollution_Exposure', 'Occupational_Hazard_Exposure'
]
input_encoded = pd.get_dummies(input_df, columns=categorical_cols)

# Buat kolom dummy yang hilang (agar cocok dengan model)
for col in model_columns:
    if col not in input_encoded.columns:
        input_encoded[col] = 0
input_encoded = input_encoded[model_columns]

# Standarisasi input
input_scaled = scaler.transform(input_encoded)

# Prediksi
if st.button("Prediksi"):
    pred = rf_model.predict(input_scaled)[0]
    proba = rf_model.predict_proba(input_scaled)[0]
    predicted_label = label_encoder.inverse_transform([pred])[0]

    st.subheader("Hasil Prediksi:")
    st.write(f"Jenis Kanker yang Diprediksi: **{predicted_label}**")

    st.subheader("Probabilitas Tiap Kelas:")
    prob_df = pd.DataFrame({
        'Jenis Kanker': label_encoder.classes_,
        'Probabilitas': np.round(proba, 4)
    }).sort_values(by='Probabilitas', ascending=False)
    st.table(prob_df)
