import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_klasifikasi_level_coding.joblib")

st.title("Klasifikasi Level Coding")
st.markdown("Klasifikasi level coding berdasarkan Hours Coding Daily, Preferred Language, Typing Speed, Import Usage dan OOP Usage")

hours_coding_daily = st.scaler("Hours Coding Daily", 1.0, 6.0, 3.0)
preferred_language = st.pills("Preferred Language" ["Python", "C++", "Java"], default = "Python")
typing_speed = st.scaler("Typing Speed", 20.0,70.0,30.0)
import_usage = st.pills("Import Usage", ["Yes, "No"], default = "No")
oop_usage = st.pills("OOP Usage", ["Yes", "No"], default = "No")

if st.button(prediksi, type="primary") :
data_baru = pd.DataFrame([[3.4,"Python",40]], columns = ["hours_coding_daily", "preferred_language", "typing_speed"])
prediksi = model.predict(data_baru)[0]
presentase = max(model.predict_proba(data_baru)[0])
st.success(f"Hasil prediksi {prediksi} dengan tingkat keyakinan {presentase*100:.2f}%")
st.balloons()
st.divider()
