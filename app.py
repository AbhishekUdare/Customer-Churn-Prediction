
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/churn_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Custom Dashboard Styling
st.markdown("""
<style>
    .stApp {
        background-color: #101827;
    }

    h1 {
        color: #38BDF8 !important;
        font-weight: 800;
    }

    h2, h3 {
        color: #E2E8F0 !important;
    }

    div[data-testid="stMetric"] {
        background-color: #1E293B;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
    }

    div[data-testid="stMetricValue"] {
        color: #38BDF8;
    }

    .stButton > button {
        background-color: #0284C7;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
        font-weight: bold;
    }

    .stButton > button:hover {
        background-color: #0369A1;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 Customer Churn Prediction System")
st.write("Predict whether a customer is likely to leave the company.")

st.divider()

# Customer Analytics
st.subheader("📈 Customer Analytics")


# Load dataset
analytics_df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Dashboard Filters
st.subheader("🔎 Dashboard Filters")

col1, col2 = st.columns(2)

with col1:
    contract_filter = st.multiselect(
        "Select Contract",
        analytics_df["Contract"].unique(),
        default=analytics_df["Contract"].unique()
    )

with col2:
    churn_filter = st.multiselect(
        "Select Churn Status",
        analytics_df["Churn"].unique(),
        default=analytics_df["Churn"].unique()
    )

# Apply filters
filtered_df = analytics_df[
    (analytics_df["Contract"].isin(contract_filter)) &
    (analytics_df["Churn"].isin(churn_filter))
]

st.write("Filtered Customers:", len(filtered_df))

# Calculate metrics
total_customers = len(analytics_df)
churned_customers = (analytics_df["Churn"] == "Yes").sum()
churn_rate = (churned_customers / total_customers) * 100

# Display metrics
col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", churned_customers)
col3.metric("Churn Rate", f"{churn_rate:.2f}%")

st.divider()

# Churn distribution chart
st.subheader("Customer Churn Distribution")

churn_counts = filtered_df["Churn"].value_counts()
st.bar_chart(churn_counts)

# Contract analysis
st.subheader("Contract-wise Customer Churn")

contract_churn = pd.crosstab(
    filtered_df["Contract"],
    filtered_df["Churn"]
)

st.bar_chart(contract_churn)

# Monthly charges analysis
st.subheader("Average Monthly Charges")

monthly_analysis = filtered_df.groupby("Churn")[
    "MonthlyCharges"
].mean()

st.bar_chart(monthly_analysis)

# Download Filtered Customer Report
st.subheader("📥 Download Customer Report")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download CSV Report",
    data=csv_data,
    file_name="customer_churn_report.csv",
    mime="text/csv"
)

# Customer details
st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

with col2:
    device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
    monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
    total = st.number_input("Total Charges", min_value=0.0, value=840.0)

# Prepare customer data
customer = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    "OnlineSecurity": security,
    "OnlineBackup": backup,
    "DeviceProtection": device,
    "TechSupport": tech,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

st.divider()

# Prediction
if st.button("Predict Customer Churn", type="primary"):
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    st.subheader("Prediction Result")

    st.metric("Churn Probability", f"{probability * 100:.2f}%")

    if prediction == 1:
        st.error("⚠️ Customer is likely to leave!")
    else:
        st.success("✅ Customer is likely to stay!")

    st.progress(float(probability))

    st.caption("Prediction is based on the trained Random Forest model.")
