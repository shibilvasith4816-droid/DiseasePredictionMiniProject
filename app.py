import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Page config
st.set_page_config(
    page_title="Disease Prediction Chatbot",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main {background-color: #f0f2f6;}
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.5em 1em;
    }
    .stMultiSelect>div {
        background-color: #ffffff;
        border-radius: 8px;
        padding: 0.5em;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar info
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3774/3774299.png", width=100)
st.sidebar.header("About")
st.sidebar.write("""
This chatbot uses a machine learning model to predict possible diseases based on selected symptoms.
""")
st.sidebar.markdown("📁 **Model:** `disease_model.pkl`")
st.sidebar.markdown("📊 **Data:** `Training.csv`")

# Load model
with open("disease_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load training data
train_df = pd.read_csv("Training.csv")
symptoms = train_df.columns[:-1]

# Main title
st.title("🩺 Disease Prediction Chatbot")
st.markdown("### 🤖 Select your symptoms below to get a prediction:")

# Multiselect input
selected_symptoms = st.multiselect("🧠 Choose your symptoms:", symptoms)

# Prediction button
if st.button("🔍 Predict Disease"):
    if not selected_symptoms:
        st.warning("⚠️ Please select at least one symptom!")
    else:
        input_data = np.zeros(len(symptoms))
        for symptom in selected_symptoms:
            input_data[list(symptoms).index(symptom)] = 1

        prediction = model.predict([input_data])[0]
        st.success(f"✅ **Predicted Disease:** `{prediction}`")

# Footer
st.markdown("---")
st.markdown(" Powered by Streamlit")