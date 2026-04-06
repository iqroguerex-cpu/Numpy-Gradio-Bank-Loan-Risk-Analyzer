import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Bank Loan Risk Analyzer", layout="centered")

st.title("🏦 Bank Loan Risk Analyzer")

# -------------------------------
# Generate Applicants
# -------------------------------
st.header("🎲 Generate Applicants")

n = st.number_input("Number of Applicants", min_value=1, value=10)

if st.button("Generate Applicants"):
    names = np.array([f"Applicant {i+1}" for i in range(int(n))])

    income = np.random.randint(30000, 150001, size=int(n))
    loan = np.random.randint(10000, 200001, size=int(n))
    credit = np.random.randint(300, 851, size=int(n))
    years = np.random.randint(0, 31, size=int(n))

    df = pd.DataFrame({
        "Applicant": names,
        "Income": income,
        "Loan": loan,
        "Credit Score": credit,
        "Years Employed": years
    })

    st.session_state["data"] = df

# Display Data
if "data" in st.session_state:
    st.subheader("📋 Applicant Data")
    st.dataframe(st.session_state["data"], use_container_width=True)


# -------------------------------
# Compute Risk
# -------------------------------
def compute_risk(df):
    dti = df["Loan"] / df["Income"]

    risk = (
        dti * 0.5
        + ((850 - df["Credit Score"]) / 850) * 0.3
        + (1 / (df["Years Employed"] + 1)) * 0.2
    )

    return dti, risk


# -------------------------------
# Financial Metrics
# -------------------------------
st.header("📊 Financial Metrics")

if st.button("Compute DTI & Risk"):
    if "data" not in st.session_state:
        st.error("Generate data first!")
    else:
        df = st.session_state["data"].copy()

        df["DTI"] = df["Loan"] / df["Income"]
        df["Risk Score"] = compute_risk(df)[1]

        st.dataframe(df[["Applicant", "DTI", "Risk Score"]])

        # 📊 Risk Distribution Chart
        st.subheader("📊 Risk Score Distribution")
        plt.figure()
        plt.hist(df["Risk Score"])
        st.pyplot(plt)


# -------------------------------
# Risk Category
# -------------------------------
st.header("⚠ Risk Category")

if st.button("Classify Risk"):
    if "data" not in st.session_state:
        st.error("Generate data first!")
    else:
        df = st.session_state["data"].copy()

        df["Risk Score"] = compute_risk(df)[1]

        df["Category"] = np.where(
            df["Risk Score"] > 0.7, "High",
            np.where(df["Risk Score"] >= 0.4, "Medium", "Low")
        )

        st.dataframe(df[["Applicant", "Risk Score", "Category"]])

        # 📊 Category Count Chart
        st.subheader("📊 Risk Category Distribution")
        counts = df["Category"].value_counts()

        plt.figure()
        plt.bar(counts.index, counts.values)
        st.pyplot(plt)


# -------------------------------
# Top Risky Applicants
# -------------------------------
st.header("🔥 Top Risky Applicants")

percent = st.number_input("Top % Applicants", value=20)

if st.button("Find Top Risky"):
    if "data" not in st.session_state:
        st.error("Generate data first!")
    else:
        df = st.session_state["data"].copy()

        df["Risk Score"] = compute_risk(df)[1]
        df = df.sort_values(by="Risk Score", ascending=False)

        count = int(np.ceil(len(df) * percent / 100))
        top_df = df.head(count)

        st.dataframe(top_df[["Applicant", "Risk Score"]])

        # 📊 Top Risk Chart
        st.subheader("📊 Top Risky Applicants")
        plt.figure()
        plt.bar(top_df["Applicant"], top_df["Risk Score"])
        plt.xticks(rotation=45)
        st.pyplot(plt)
