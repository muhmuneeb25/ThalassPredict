import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration
st.set_page_config(
    page_title="Thalassemia Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern UI
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .status-normal { color: #28a745; font-weight: bold; }
    .status-carrier { color: #ffc107; font-weight: bold; }
    .status-suspected { color: #dc3545; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# Load resources
@st.cache_resource
def load_model_resources():
    try:
        model = joblib.load('models/thalassemia_model.pkl')
        le = joblib.load('models/label_encoder.pkl')
        features = joblib.load('models/feature_names.pkl')
        return model, le, features
    except FileNotFoundError:
        st.error("Model files not found. Please run train_model.py first.")
        return None, None, None

model, le, features = load_model_resources()

# Sidebar Navigation
st.sidebar.title("🩺 Navigation")
page = st.sidebar.radio("Go to", ["Home & Prediction", "Data Insights", "Model Performance"])

if page == "Home & Prediction":
    st.title("🩺 Thalassemia Prediction System")
    st.write("Enter patient clinical data to predict Thalassemia status.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Patient Clinical Data")
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Age (Years)", min_value=0.0, max_value=120.0, value=25.0)
                gender = st.selectbox("Gender", ["Male", "Female"])
                hba0 = st.number_input("HbA0 (%)", value=85.0)
                hba2 = st.number_input("HbA2 (%)", value=2.5)
                hbf = st.number_input("HbF (%)", value=0.5)
            with c2:
                s_window = st.number_input("S-Window", value=0.0)
                unknown = st.number_input("Unknown", value=0.0)
                rbc = st.number_input("RBC (10^12/L)", value=4.5)
                hb = st.number_input("HB (g/dL)", value=13.0)
                mcv = st.number_input("MCV (fL)", value=85.0)
            with c3:
                mch = st.number_input("MCH (pg)", value=28.0)
                mchc = st.number_input("MCHC (g/dL)", value=33.0)
                rdwcv = st.number_input("RDW-CV (%)", value=13.0)
                weekness = st.selectbox("Weakness", ["No", "Yes"])
                jaundice = st.selectbox("Jaundice", ["No", "Yes"])
            
            submit = st.form_submit_button("Predict Result")
            
    if submit:
        if model:
            # Prepare input data
            gender_val = 1 if gender == "Male" else 0
            weekness_val = 1 if weekness == "Yes" else 0
            jaundice_val = 1 if jaundice == "Yes" else 0
            
            input_data = np.array([[age, gender_val, hba0, hba2, hbf, s_window, unknown, rbc, hb, mcv, mch, mchc, rdwcv, weekness_val, jaundice_val]])
            prediction = model.predict(input_data)[0]
            prediction_label = le.inverse_transform([prediction])[0]
            
            with col2:
                st.subheader("Prediction Result")
                status_class = ""
                icon = ""
                if prediction_label == "Normal":
                    status_class = "status-normal"
                    icon = "🟢"
                elif prediction_label == "Carrier":
                    status_class = "status-carrier"
                    icon = "🟡"
                else:
                    status_class = "status-suspected"
                    icon = "🔴"
                
                st.markdown(f"""
                <div class="prediction-card">
                    <h3>Result: <span class="{status_class}">{prediction_label} {icon}</span></h3>
                    <p>Based on the provided clinical parameters, the patient is classified as <b>{prediction_label}</b>.</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Show probabilities if available
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(input_data)[0]
                    prob_df = pd.DataFrame({
                        "Class": le.classes_,
                        "Probability": probs
                    })
                    st.write("Prediction Confidence:")
                    st.bar_chart(prob_df.set_index("Class"))
        else:
            st.error("Model not loaded.")

elif page == "Data Insights":
    st.title("📊 Dataset Insights")
    st.write("Exploratory Data Analysis of the Thalassemia Dataset.")
    
    if os.path.exists('plots/class_distribution.png'):
        st.image('plots/class_distribution.png', caption="Class Distribution")
    
    if os.path.exists('plots/correlation_heatmap.png'):
        st.image('plots/correlation_heatmap.png', caption="Feature Correlation Heatmap")
        
    if os.path.exists('plots/hba2_distribution.png'):
        st.image('plots/hba2_distribution.png', caption="HbA2 Levels by Diagnosis")

elif page == "Model Performance":
    st.title("📈 Model Performance")
    
    try:
        results = joblib.load('models/training_results.pkl')
        
        # Display summary table
        metrics = []
        for name, res in results.items():
            metrics.append({"Model": name, "Accuracy": res["Accuracy"]})
        
        st.table(pd.DataFrame(metrics))
        
        selected_model = st.selectbox("Detailed Report for:", list(results.keys()))
        if selected_model:
            st.json(results[selected_model]["Report"])
            
    except FileNotFoundError:
        st.info("No training results found. Run train_model.py to generate metrics.")

st.sidebar.markdown("---")
st.sidebar.info("Developed by M. Muneeb\nAI-Based Thalassemia Prediction System")
