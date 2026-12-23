import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Drug Safety Reporting System",
    page_icon="💊"
)

st.title("💊 Drug Safety & Adverse Reaction Reporting System")

st.write("Welcome to our Healthcare AI/ML Project!")

st.subheader("Patient Information")

patient_name = st.text_input("Patient Name")
age = st.number_input("Patient Age", min_value=1, max_value=120)
gender = st.selectbox("Gender", ["Female", "Male", "Other"])

st.subheader("Medicine Information")

medicine = st.text_input("Medicine Name")
reaction = st.text_area("Adverse Drug Reaction")

if st.button("Submit Report"):
    if patient_name and medicine and reaction:
        st.success("Report submitted successfully!")
    else:
        st.warning("Please fill all required fields.")