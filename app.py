import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Salary Intelligence",
    page_icon="💎",
    layout="wide"
)

# ---------------- LOAD MODEL & DATA ----------------
model = joblib.load("salary_model.pkl")
df = pd.read_csv("dataset/Salary_data.csv")

# Normalize column names exactly like train.py does
df.columns = (
    df.columns.str.strip()
    .str.replace(r"[\s_]+", "", regex=True)
    .str.lower()
)

# Feature name the model was trained with (falls back to first column)
if hasattr(model, "feature_names_in_"):
    feature = model.feature_names_in_[0]
else:
    feature = df.columns[0]

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: #0B1120;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background: #111C32;
}
.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}
h1, h2, h3 {
    color: #F8FAFC !important;
}
p, label {
    color: #CBD5E1;
}
div[data-testid="stMetric"] {
    background: #16243B;
    border: 1px solid #293D5B;
    padding: 20px;
    border-radius: 14px;
}
div[data-testid="stMetricValue"] {
    color: #60A5FA;
}
.stButton button {
    background: #2563EB;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: 600;
}
.stButton button:hover {
    background: #1D4ED8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("💎 SALARY IQ")
st.sidebar.caption("MACHINE LEARNING PLATFORM")

page = st.sidebar.selectbox(
    "NAVIGATION",
    ["Dashboard", "Model Insights", "About Project"]
)

st.sidebar.divider()
st.sidebar.caption("POWERED BY LINEAR REGRESSION")
st.sidebar.success("Model loaded successfully")

# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.title("Salary Intelligence Dashboard")
    st.caption("AI-powered employee salary estimation platform")

    st.divider()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Prediction Controls")

        experience = st.slider(
            "Years of Experience",
            min_value=0.0,
            max_value=10.5,
            value=2.0,
            step=0.5
        )

        st.write(f"Selected Experience: **{experience} years**")

        predict = st.button(
            "⚡ Generate Salary Prediction",
            use_container_width=True
        )

    with col2:
        st.subheader("Employee Profile")

        st.metric("Experience", f"{experience} Years")
        st.metric("Dataset Records", len(df))
        st.metric("ML Algorithm", "Linear Regression")

    if predict:
        input_data = pd.DataFrame({feature: [experience]})

        prediction = model.predict(input_data)[0]
        monthly = prediction / 12

        st.divider()
        st.subheader("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("Annual Salary", f"₹{prediction:,.0f}")
        c2.metric("Monthly Salary", f"₹{monthly:,.0f}")
        c3.metric("Experience", f"{experience} Years")

        st.success("Salary prediction generated successfully.")

        st.caption(
            "This is an educational estimate based on a small "
            "synthetic dataset, not a real-world salary benchmark."
        )

    st.divider()

    st.subheader("Experience vs Salary Analysis")

    fig, ax = plt.subplots(figsize=(11, 4))

    fig.patch.set_facecolor("#0B1120")
    ax.set_facecolor("#16243B")

    ax.scatter(
        df.iloc[:, 0],
        df.iloc[:, 1],
        color="#60A5FA",
        s=65,
        label="Actual Salary"
    )

    x_values = pd.DataFrame({feature: sorted(df.iloc[:, 0])})
    y_values = model.predict(x_values)

    ax.plot(
        x_values[feature],
        y_values,
        color="#A78BFA",
        linewidth=2.5,
        label="Regression Line"
    )

    ax.set_xlabel("Years of Experience", color="white")
    ax.set_ylabel("Salary", color="white")
    ax.set_title("Salary Growth Trend", color="white", fontsize=14)

    ax.tick_params(colors="white")
    ax.grid(alpha=0.15)
    ax.legend(facecolor="#16243B", labelcolor="white")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ---------------- MODEL INSIGHTS ----------------
elif page == "Model Insights":

    st.title("Model Performance")
    st.caption("Understanding the trained regression model")

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )

    # Keep X as a DataFrame (with column name) to match how the model was trained
    X = df.iloc[:, [0]]
    y = df.iloc[:, 1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    a, b, c, d = st.columns(4)

    a.metric("R² Score", f"{r2:.3f}")
    b.metric("MAE", f"₹{mae:,.0f}")
    c.metric("RMSE", f"₹{rmse:,.0f}")
    d.metric("MSE", f"{mse:,.0f}")

    st.divider()

    st.subheader("Actual vs Predicted")

    result = pd.DataFrame({
        "Experience": X_test.iloc[:, 0].values,
        "Actual Salary": y_test.values,
        "Predicted Salary": predictions.round(2)
    })

    st.dataframe(result, use_container_width=True)

    st.info(
        "Metrics are calculated on a held-out test split. "
        "The dataset is small, so these results are only educational."
    )

# ---------------- ABOUT ----------------
else:

    st.title("About Salary Intelligence")

    st.write("""
    Salary Intelligence is a beginner Machine Learning project.

    **Objective:** Estimate employee salary using years of experience.

    **Technology Stack**
    - Python
    - Pandas and NumPy
    - Matplotlib
    - Scikit-learn
    - Linear Regression
    - Joblib
    - Streamlit

    **Model:** Supervised Machine Learning — Regression.
    """)

    st.info("This project is designed for learning and demonstration.")

st.divider()

st.caption("SALARY IQ | Machine Learning Project | Built with Python")
