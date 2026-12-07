import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Churn Pelanggan",
    page_icon="📉",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "churn_pipeline.joblib")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"File model tidak ditemukan: {MODEL_PATH}")
        st.stop()

    return joblib.load(MODEL_PATH)

model = load_model()


def add_features(d):
    d = d.copy()
    svc = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    d["NumServices"] = (d[svc] == "Yes").sum(axis=1)
    d["AvgChargePerMonth"] = d["TotalCharges"] / (d["tenure"] + 1)
    d["TenureGroup"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    return d

st.title("📉 Prediksi Customer Churn - Telco")
st.caption("Mini Project Machine Learning | Model: Gradient Boosting + pipeline preprocessing")

with st.form("form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Profil")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (bulan)", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check",
                                                   "Bank transfer (automatic)", "Credit card (automatic)"])
    with c2:
        st.subheader("Layanan")
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        opts = ["Yes", "No", "No internet service"]
        sec = st.selectbox("Online Security", opts)
        bkp = st.selectbox("Online Backup", opts)
    with c3:
        st.subheader("Layanan (lanjutan) & Biaya")
        dev = st.selectbox("Device Protection", opts)
        tech = st.selectbox("Tech Support", opts)
        stv = st.selectbox("Streaming TV", opts)
        smv = st.selectbox("Streaming Movies", opts)
        monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0, step=0.5)
        total = st.number_input("Total Charges", 0.0, 10000.0, float(monthly * max(tenure, 1)), step=10.0)
    submit = st.form_submit_button("Prediksi", use_container_width=True)

if submit:
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": sec, "OnlineBackup": bkp, "DeviceProtection": dev, "TechSupport": tech,
        "StreamingTV": stv, "StreamingMovies": smv, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total}])
    X = add_features(row)
    prob = float(model.predict_proba(X)[0, 1])

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Probabilitas churn", f"{prob:.1%}")
    if prob >= 0.5:
        m2.error("⚠️ Berisiko tinggi churn")
        st.write("**Saran:** tawarkan promo retensi, upgrade ke kontrak lebih panjang, atau paket TechSupport/OnlineSecurity.")
    elif prob >= 0.3:
        m2.warning("Risiko sedang")
    else:
        m2.success("✅ Risiko rendah")
    st.progress(min(prob, 1.0))
