import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from datetime import datetime

# ===================== PAGE SETUP =====================
st.set_page_config(page_title="CKD Prediction System", layout="wide")

# ===================== CUSTOM STYLING =====================
st.markdown("""
    <style>
    body {
        background-color: #f4f9ff;
    }
    .main-title {
        text-align: center;
        color: #004aad;
        font-size: 36px;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .sub-title {
        text-align: center;
        color: #0b5345;
        font-size: 18px;
        margin-bottom: 20px;
    }
    .result-box {
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ===================== LOAD MODEL =====================
model = joblib.load("model.pkl")
df = pd.read_csv("ckd_dataset.csv")

# Clean data for accuracy display
df = df.replace("?", np.nan).dropna()
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == "object" and col != "classification":
        df[col] = le.fit_transform(df[col])
X = df.drop(["id", "classification"], axis=1)
y = LabelEncoder().fit_transform(df["classification"])
train_acc = model.score(X, y)

# ===================== SIDEBAR MENU =====================
st.sidebar.title("📋 Navigation Menu")
menu = st.sidebar.radio("Go to:", ["🏠 Prediction Page", "📅 Doctor Appointment", "🗂 View Saved Reports"])

# ==========================================================================================
# 🏠 PAGE 1 – PREDICTION PAGE
# ==========================================================================================
if menu == "🏠 Prediction Page":
    st.markdown('<p class="main-title">Chronic Kidney Disease Prediction System</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="sub-title">Model Accuracy on Training Data: <b>{train_acc*100:.2f}%</b></p>', unsafe_allow_html=True)
    st.write("Fill out patient details below for prediction:")

    # Input Fields
    patient_name = st.text_input("👤 Patient Name", placeholder="Enter patient full name")
    age = st.number_input("Age", min_value=1, max_value=120, value=32)
    bp = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    sg = st.number_input("Specific Gravity", format="%.3f", value=1.015)
    al = st.number_input("Albumin", min_value=0, max_value=5, value=0)
    su = st.number_input("Sugar", min_value=0, max_value=5, value=0)
    rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"], index=0)
    pc = st.selectbox("Pus Cell", ["normal", "abnormal"], index=0)
    pcc = st.selectbox("Pus Cell Clumps", ["notpresent", "present"], index=0)
    ba = st.selectbox("Bacteria", ["notpresent", "present"], index=0)
    htn = st.selectbox("Hypertension", ["no", "yes"], index=0)
    dm = st.selectbox("Diabetes Mellitus", ["no", "yes"], index=0)
    cad = st.selectbox("Coronary Artery Disease", ["no", "yes"], index=0)
    appet = st.selectbox("Appetite", ["good", "poor"], index=0)
    pe = st.selectbox("Pedal Edema", ["no", "yes"], index=0)
    ane = st.selectbox("Anemia", ["no", "yes"], index=0)
    bgr = st.number_input("Blood Glucose Random", value=82)
    bu = st.number_input("Blood Urea", value=13)
    sc = st.number_input("Serum Creatinine", value=0.75)
    sod = st.number_input("Sodium", value=140)
    pot = st.number_input("Potassium", value=4.1)
    hemo = st.number_input("Hemoglobin", value=14.5)
    pcv = st.number_input("Packed Cell Volume", value=42)
    wc = st.number_input("White Blood Cell Count", value=6800)
    rc = st.number_input("Red Blood Cell Count", value=4.8)

    features = [
        'age','bp','sg','al','su','rbc','pc','pcc','ba','bgr',
        'bu','sc','sod','pot','hemo','pcv','wc','rc',
        'htn','dm','cad','appet','pe','ane'
    ]

    if st.button("🔍 Predict Result", use_container_width=True):
        try:
            patient_data = {
                "age": age, "bp": bp, "sg": sg, "al": al, "su": su,
                "rbc": rbc, "pc": pc, "pcc": pcc, "ba": ba, "bgr": bgr,
                "bu": bu, "sc": sc, "sod": sod, "pot": pot, "hemo": hemo,
                "pcv": pcv, "wc": wc, "rc": rc,
                "htn": htn, "dm": dm, "cad": cad, "appet": appet, "pe": pe, "ane": ane
            }

            # Encode categorical columns
            cat_map = {
                'rbc': ['normal','abnormal'],
                'pc': ['normal','abnormal'],
                'pcc': ['notpresent','present'],
                'ba': ['notpresent','present'],
                'htn': ['no','yes'],
                'dm': ['no','yes'],
                'cad': ['no','yes'],
                'appet': ['good','poor'],
                'pe': ['no','yes'],
                'ane': ['no','yes']
            }
            for col, vals in cat_map.items():
                le = LabelEncoder()
                le.fit(vals)
                patient_data[col] = le.transform([patient_data[col]])[0]

            X_new = pd.DataFrame([patient_data], columns=features)
            prob = model.predict_proba(X_new)[0][1]
            threshold = 0.5

            st.markdown("---")
            st.subheader("📊 Prediction Result")
            if patient_name:
                st.write(f"**👩‍⚕️ Patient Name:** {patient_name}")

            if prob > threshold:
                result = "Positive for Kidney Disease"
                st.markdown(
                    f'<div class="result-box" style="background-color:#f8d7da; color:#721c24;">'
                    f'{result} (Risk: {prob*100:.1f}%)</div>',
                    unsafe_allow_html=True
                )
                st.write("### ✅ Health Instructions:")
                st.write("1. Consult a nephrologist immediately.")
                st.write("2. Maintain hydration and avoid high-salt foods.")
                st.write("3. Monitor blood pressure regularly.")
                st.write("4. Avoid self-medication.")
                st.write("5. Follow a kidney-friendly diet.")

            else:
                result = "Negative for Kidney Disease"
                st.markdown(
                    f'<div class="result-box" style="background-color:#d4edda; color:#155724;">'
                    f'{result} (Risk: {prob*100:.1f}%)</div>',
                    unsafe_allow_html=True
                )
                st.write("### 🩹 Health Maintenance Tips:")
                st.write("1. You are currently not at risk, maintain a balanced diet.")
                st.write("2. Exercise regularly.")
                st.write("3. Avoid excessive salt and junk food.")
                st.write("4. Check BP & sugar occasionally.")
                st.write("5. Get routine health checkups.")

            # Save result
            report = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Patient Name": patient_name,
                "Result": result,
                "Risk %": round(prob * 100, 2)
            }
            df_report = pd.DataFrame([report])
            if os.path.exists("prediction_reports.csv"):
                df_report.to_csv("prediction_reports.csv", mode='a', header=False, index=False)
            else:
                df_report.to_csv("prediction_reports.csv", index=False)
            st.success("✅ Prediction result saved successfully!")

        except Exception as e:
            st.error(f"Error during prediction: {e}")

# ==========================================================================================
# 📅 PAGE 2 – DOCTOR APPOINTMENT PAGE
# ==========================================================================================
elif menu == "Doctor Appointment":
    st.markdown('<p class="main-title">Doctor Appointment Booking</p>', unsafe_allow_html=True)
    st.write("Fill out the form to book your consultation.")

    with st.form("appointment_form"):
        name = st.text_input("Patient Name")
        hospital_options = ["Apollo Hospitals", "Fortis", "Manipal", "Kaveri", "Global Hospital", "Other"]
        hospital = st.selectbox("🏥 Select Hospital", hospital_options)
        if hospital == "Other":
            hospital = st.text_input("Enter Hospital Name")

        date = st.date_input("📅 Preferred Date")
        time = st.time_input("⏰ Preferred Time")
        contact = st.text_input("📞 Contact Number")
        reason = st.text_area("🩺 Additional Notes / Symptoms")

        submit = st.form_submit_button("✅ Confirm Appointment")

    if submit:
        if name and contact:
            # Save appointment
            appt_data = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Patient Name": name,
                "Hospital": hospital,
                "Date": date,
                "Time": time,
                "Contact": contact,
                "Reason": reason
            }
            df_appt = pd.DataFrame([appt_data])
            if os.path.exists("appointments.csv"):
                df_appt.to_csv("appointments.csv", mode='a', header=False, index=False)
            else:
                df_appt.to_csv("appointments.csv", index=False)

            st.success(f"Appointment booked successfully for **{name}** at **{hospital}** on **{date} at {time}**.")
            st.info("⚠️ (Demo Only) — Appointment details saved locally for record.")
        else:
            st.error("Please fill all required fields.")

# ==========================================================================================
# 🗂 PAGE 3 – VIEW SAVED REPORTS
# ==========================================================================================
elif menu == "🗂 View Saved Reports":
    st.markdown('<p class="main-title">Saved Reports & Appointments</p>', unsafe_allow_html=True)

    st.subheader("📊 Prediction Reports")
    if os.path.exists("prediction_reports.csv"):
        data = pd.read_csv("prediction_reports.csv")
        st.dataframe(data)
    else:
        st.warning("No prediction reports found.")

    st.subheader("Appointments")
    if os.path.exists("appointments.csv"):
        data2 = pd.read_csv("appointments.csv")
        st.dataframe(data2)
    else:
        st.warning("No appointments booked yet.")
