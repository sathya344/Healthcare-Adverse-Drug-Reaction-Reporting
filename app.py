import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime
import sqlite3
import os

def init_db():
    conn = sqlite3.connect("adr_reports.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            age INTEGER,
            gender TEXT,
            drug_name TEXT,
            dosage TEXT,
            reaction TEXT,
            severity TEXT,
            reporter_name TEXT,
            reporter_email TEXT
        )
    """)

    conn.commit()
    conn.close()

init_db()

st.set_page_config(
    page_title="Drug Safety ADR Reporting",
    page_icon="💊",
    layout="centered"
)

st.title("💊 Drug Safety – ADR Reporting System")
st.write("Adverse Drug Reaction Reporting Form")

st.subheader("Patient Information")

patient_name = st.text_input("Patient Name")
age = st.number_input("Patient Age", min_value=1, max_value=120, step=1)
gender = st.selectbox("Gender", ["Select", "Male", "Female", "Other"])

st.subheader("Drug Information")

drug_name = st.text_input("Drug Name")
dosage = st.text_input("Drug Dosage")

reaction = st.text_area("Describe the Adverse Reaction")

severity = st.selectbox(
    "Reaction Severity",
    ["Select", "Mild", "Moderate", "Severe"]
)

st.subheader("Reporter Information")

reporter_name = st.text_input("Reporter Name")
reporter_email = st.text_input("Reporter Email")

if st.button("Submit Report"):

    if not patient_name or not drug_name or not reaction:
        st.warning("Please fill in all required fields.")

    else:
        report = {
            "Patient Name": patient_name,
            "Age": age,
            "Gender": gender,
            "Drug Name": drug_name,
            "Dosage": dosage,
            "Reaction": reaction,
            "Severity": severity,
            "Reporter": reporter_name,
            "Email": reporter_email,
            "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        df = pd.DataFrame([report])

        try:
            old_data = pd.read_csv("adr_reports.csv")
            df = pd.concat([old_data, df], ignore_index=True)
        except FileNotFoundError:
            pass 

        df.to_csv("adr_reports.csv", index=False)

        st.success("Report submitted successfully!")

        st.write("All Submitted Reports")
        st.dataframe(df)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
           label="Download ADR Reports",
           data=csv,
           file_name="ADR_Reports.csv",
           mime="text/csv"
       )
        st.title("ADR Analytics Dashboard")

        st.subheader("Total ADR Reports")
        st.metric("Total Reports", len(df))

        st.write(df.columns.tolist())

        st.subheader("Medicine-wise ADR Reports")
        medicine_counts = df["Drug Name"].value_counts()
        st.bar_chart(medicine_counts)

        st.subheader("Reaction-wise ADR Reports")
        reaction_counts = df["Reaction"].value_counts()
        st.bar_chart(reaction_counts)
        
        st.subheader("ADR Severity Analysis")

        severity_counts = df["Severity"].value_counts()

        st.bar_chart(severity_counts)
        
        st.subheader("Severity Summary")
        st.write(severity_counts)

        st.subheader("ADR Risk Analysis Dashboard")

        total_reports = len(df)

        mild_cases = (df["Severity"] == "Mild").sum()
        moderate_cases = (df["Severity"] == "Moderate").sum()
        severe_cases = (df["Severity"] == "Severe").sum()
        
        st.subheader("High-Risk ADR Reports")

        high_risk_df = df[df["Severity"] == "Severe"]

        st.dataframe(high_risk_df)
       
        if total_reports > 0:
            high_risk_percentage = (severe_cases / total_reports) * 100
        else:
            high_risk_percentage = 0

        st.metric("High-Risk ADR Percentage", f"{high_risk_percentage:.2f}%")

        st.metric("Total ADR Reports", total_reports)
        st.metric("Mild Cases", mild_cases)
        st.metric("Moderate Cases", moderate_cases)
        st.metric("Severe Cases", severe_cases)

        # ADR Risk Classification

        st.subheader("ADR Risk Classification")

        risk_df = df.copy()

        risk_df["Risk Classification"] = risk_df["Severity"].map({
            "Mild": "Low Risk",
            "Moderate": "Moderate Risk",
            "Severe": "High Risk"
        })

        st.dataframe(risk_df)

        st.subheader("ADR Risk Summary")

        risk_counts = risk_df["Risk Classification"].value_counts()

        st.bar_chart(risk_counts)

        st.subheader("ADR Risk Percentage Analysis")

        total_risk_reports = len(risk_df)

        high_risk_cases = (risk_df["Risk Classification"] == "High Risk").sum()

        if total_risk_reports > 0:
            high_risk_percentage = (high_risk_cases / total_risk_reports) * 100
        else:
            high_risk_percentage = 0

        st.metric("Total ADR Reports", total_risk_reports)

        st.metric("High Risk Cases", high_risk_cases)

        st.metric("High Risk ADR Percentage", f"{high_risk_percentage:.2f}%")

        st.subheader("🤖 AI-Based ADR Risk Prediction")

        st.write("Predict the risk level of an Adverse Drug Reaction based on severity.")

        risk_level = st.selectbox(
            "Select ADR Severity",
            ["Mild", "Moderate", "Severe"]
        
        )

        if risk_level == "Mild":
            st.success("Predicted Risk: Low")
        elif risk_level == "Moderate":
            st.warning("Predicted Risk: Medium")
        else:
            st.error("Predicted Risk: High")

        # Machine Learning Training Data

        import pandas as pd

        ml_data = {
            "Age": [25, 35, 45, 60, 50, 30, 65, 40, 55],
            "Severity": [1, 2, 3, 3, 2, 1, 3, 2, 3],
            "Risk": [0, 1, 2, 2, 1, 0, 2, 1, 2]
        }

        ml_df = pd.DataFrame(ml_data)

        st.subheader("Machine Learning Training Data")
        st.dataframe(ml_df)

        X = ml_df[["Age", "Severity"]]
        y = ml_df["Risk"]

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)

        st.subheader("ML Model Training")
        st.success("Machine Learning Model Trained Successfully!")

        st.subheader("🔍 ML-Based Patient Risk Prediction")

        patient_age = st.number_input(
            "Enter Patient Age",
            min_value=1,
            max_value=120,
            value=30
        )

        patient_severity = st.selectbox(
            "Select Patient Severity for ML",
            ["Mild", "Moderate", "Severe"]
        )

        severity_value = {
            "Mild": 1,
            "Moderate": 2,
            "Severe": 3
       }

        if st.button("Predict Patient Risk"):
            prediction = model.predict(
                pd.DataFrame(
                    [[patient_age, severity_value[patient_severity]]],
                    columns=["Age", "Severity"]
                )
            )

            risk_labels = {
                0: "Low Risk",
                1: "Moderate Risk",
                2: "High Risk"
            }

            st.success(f"ML Predicted Risk: {risk_labels[prediction[0]]}")
