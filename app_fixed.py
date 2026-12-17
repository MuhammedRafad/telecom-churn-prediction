# Streamlit Churn App (corrected: no scaler, model gets the same raw numbers it was trained on)
import streamlit as st
import numpy as np
import pandas as pd
import joblib

model=joblib.load("rf_model.pkl")
label_encoders=joblib.load("label_encoders.pkl")
ohe=joblib.load("onehot_encoder.pkl")

st.set_page_config(page_title="Telecom Customer Churn Prediction",page_icon="📞",layout="centered")

st.markdown("""
<style>
.stApp{background:linear-gradient(to right,#0f172a,#1e3a8a);}
h1,h3,label,p{color:white!important;}
.stButton>button{background:#FF6A00;color:white;border-radius:10px;width:100%;height:48px;font-weight:bold;}
</style>
""",unsafe_allow_html=True)

st.title("📞 Telecom Customer Churn Prediction")
st.write("AI-powered churn prediction system")

c1,c2=st.columns(2)
with c1:
    gender=st.selectbox("Gender",["Male","Female"])
    partner=st.selectbox("Partner",["Yes","No"])
    phone=st.selectbox("Phone Service",["Yes","No"])
    paperless=st.selectbox("Paperless Billing",["Yes","No"])
with c2:
    senior=st.selectbox("Senior Citizen",["No","Yes"])
    dependents=st.selectbox("Dependents",["Yes","No"])
    tenure=st.slider("Tenure (Months)",0,72,12)

multiple=st.selectbox("Multiple Lines",["Yes","No","No phone service"])
internet=st.selectbox("Internet Service",["DSL","Fiber optic","No"])
online_security=st.selectbox("Online Security",["Yes","No","No internet service"])
online_backup=st.selectbox("Online Backup",["Yes","No","No internet service"])
device_protection=st.selectbox("Device Protection",["Yes","No","No internet service"])
tech_support=st.selectbox("Tech Support",["Yes","No","No internet service"])
stream_tv=st.selectbox("Streaming TV",["Yes","No","No internet service"])
stream_movies=st.selectbox("Streaming Movies",["Yes","No","No internet service"])
monthly_charges=st.slider("Monthly Charges",0.0,200.0,70.0,0.5)
total_charges=st.slider("Total Charges",0.0,10000.0,1000.0,10.0)
contract=st.selectbox("Contract",["Month-to-month","One year","Two year"])
payment=st.selectbox("Payment Method",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])

features = model.feature_names_in_

data = {col: 0 for col in features}

data["gender"] = label_encoders["gender"].transform([gender])[0]
data["Partner"] = label_encoders["Partner"].transform([partner])[0]
data["Dependents"] = label_encoders["Dependents"].transform([dependents])[0]
data["PhoneService"] = label_encoders["PhoneService"].transform([phone])[0]
data["PaperlessBilling"] = label_encoders["PaperlessBilling"].transform([paperless])[0]

data["SeniorCitizen"] = 1 if senior == "Yes" else 0

# numeric values are used as they are (the model was trained on raw values, no scaling)
data["tenure"] = tenure
data["MonthlyCharges"] = monthly_charges
data["TotalCharges"] = total_charges

cat_features = [[
    multiple,
    internet,
    online_security,
    online_backup,
    device_protection,
    tech_support,
    stream_tv,
    stream_movies,
    contract,
    payment
]]

encoded = ohe.transform(cat_features)
encoded_cols = ohe.get_feature_names_out()

for col, val in zip(encoded_cols, encoded[0]):
    data[col] = val

input_array = np.array([data[col] for col in features]).reshape(1, -1)

# ===========================
# Prediction
# ===========================

if st.button("🔍 Predict Churn", use_container_width=True):

    input_df = pd.DataFrame(input_array, columns=features)
    prediction = model.predict(input_df)[0]
    churn_prob = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("❌ Customer is likely to Churn")
    else:
        st.success("✅ Customer is NOT likely to Churn")

    st.metric("Churn probability", f"{churn_prob*100:.1f}%")

    st.divider()

    st.subheader("📋 Selected Features")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Gender", gender)
        st.metric("Senior Citizen", senior)
        st.metric("Partner", partner)
        st.metric("Dependents", dependents)
        st.metric("Tenure", f"{tenure} Months")
        st.metric("Phone Service", phone)
        st.metric("Multiple Lines", multiple)
        st.metric("Internet Service", internet)
        st.metric("Online Security", online_security)
        st.metric("Online Backup", online_backup)

    with col2:
        st.metric("Device Protection", device_protection)
        st.metric("Tech Support", tech_support)
        st.metric("Streaming TV", stream_tv)
        st.metric("Streaming Movies", stream_movies)
        st.metric("Paperless Billing", paperless)
        st.metric("Monthly Charges", f"₹{monthly_charges:.2f}")
        st.metric("Total Charges", f"₹{total_charges:.2f}")
        st.metric("Contract", contract)
        st.metric("Payment Method", payment)
