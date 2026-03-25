import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --------------------------------------------------
# App Title
# --------------------------------------------------
st.set_page_config(page_title="Student Dropout Risk System", layout="wide")
st.title("🎓 Student Dropout Early Warning System")

st.write(
    "This tool helps academic advisors identify students who are at risk of dropping out early in the semester."
)

# --------------------------------------------------
# Load trained model
# --------------------------------------------------
model = joblib.load("dropout_model.pkl")

# --------------------------------------------------
# Upload CSV
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Student CSV File", type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # --------------------------------------------------
    # Predict risk scores
    # --------------------------------------------------
    risk_scores = model.predict_proba(df)[:, 1]
    df["risk_score"] = risk_scores

    # --------------------------------------------------
    # Risk Labels
    # --------------------------------------------------
    def get_risk_label(score):
        if score > 0.7:
            return "High"
        elif score > 0.4:
            return "Medium"
        else:
            return "Low"

    df["risk_label"] = df["risk_score"].apply(get_risk_label)
    df["predicted_dropout"] = (df["risk_score"] > 0.5).astype(int)

    # --------------------------------------------------
    # Top 20 High Risk Students
    # --------------------------------------------------
    st.subheader("🚨 Top 20 High-Risk Students")

    top_risk = df.sort_values("risk_score", ascending=False).head(20)
    st.dataframe(
        top_risk[["risk_score", "risk_label", "predicted_dropout"]],
        use_container_width=True
    )

    # --------------------------------------------------
    # Select Student
    # --------------------------------------------------
    st.subheader("🔍 Check Individual Student Risk")

    student_index = st.selectbox(
        "Select Student (by row index)", df.index
    )

    st.write("**Risk Score:**", round(df.loc[student_index, "risk_score"], 2))
    st.write("**Risk Level:**", df.loc[student_index, "risk_label"])

    # --------------------------------------------------
    # Feature Importance (Simple Explanation)
    # --------------------------------------------------
    st.subheader("📌 Top Reasons for Dropout Risk")

    st.markdown(
        """
        Based on model behavior and data patterns, students are usually flagged as high risk due to:

        - 📉 Low class participation (raised hands, discussions)
        - 📚 Low usage of learning resources
        - 🚫 High number of absences
        - 🔕 Low engagement with announcements
        """
    )

else:
    st.info("⬆️ Please upload a CSV file to get started.")
