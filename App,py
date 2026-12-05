import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(
    page_title="Fabric GSM vs. Strength Estimator",
    page_icon="🧵",
    layout="centered"
)

st.title("🧵 Fabric GSM vs. Strength Estimator")
st.write(
    "A simple machine-learning app that estimates fabric strength "
    "using fabric GSM and yarn count."
)

st.info(
    "Educational demo: the app uses a generated sample dataset. "
    "Its predictions are illustrative and should not be used for actual "
    "fabric quality approval or production decisions."
)

@st.cache_data
def create_sample_data(n_samples=250, random_state=42):
    """Create a reproducible synthetic dataset for this demonstration."""
    rng = np.random.default_rng(random_state)

    gsm = rng.uniform(80, 350, n_samples)
    yarn_count = rng.uniform(10, 60, n_samples)

    # Synthetic relationship: strength generally rises with GSM and yarn count,
    # with random variation. This is not a real textile test-data equation.
    strength = (
        0.34 * gsm
        + 1.15 * yarn_count
        + 0.0015 * gsm * yarn_count
        + rng.normal(0, 8, n_samples)
    )
    strength = np.maximum(strength, 1)

    return pd.DataFrame({
        "GSM": np.round(gsm, 2),
        "Yarn_Count": np.round(yarn_count, 2),
        "Strength": np.round(strength, 2)
    })

data = create_sample_data()

# Train a simple multiple linear regression model.
X = data[["GSM", "Yarn_Count"]]
y = data["Strength"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

st.subheader("Enter fabric details")

col1, col2 = st.columns(2)
with col1:
    gsm_input = st.number_input(
        "Fabric GSM (g/m²)",
        min_value=50.0,
        max_value=500.0,
        value=180.0,
        step=1.0
    )

with col2:
    yarn_input = st.number_input(
        "Yarn count (Ne)",
        min_value=5.0,
        max_value=100.0,
        value=30.0,
        step=1.0
    )

if st.button("Estimate Fabric Strength", type="primary", use_container_width=True):
    input_data = pd.DataFrame({
        "GSM": [gsm_input],
        "Yarn_Count": [yarn_input]
    })
    estimated_strength = model.predict(input_data)[0]

    st.success(f"Estimated strength: **{estimated_strength:.2f} (sample units)**")
    st.caption(
        "The output is in the same arbitrary strength scale as the synthetic "
        "training data; it is not a standardized breaking-force unit."
    )

st.divider()

st.subheader("Model information")
metric1, metric2 = st.columns(2)
metric1.metric("Mean Absolute Error", f"{mae:.2f}")
metric2.metric("R² score", f"{r2:.3f}")

st.write(
    "Algorithm: **Multiple Linear Regression (scikit-learn)**  \n"
    "Input features: **GSM** and **Yarn Count (Ne)**  \n"
    "Target: **Sample fabric strength**"
)

with st.expander("Preview generated sample dataset"):
    st.dataframe(data.head(20), use_container_width=True)

csv_data = data.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download sample dataset (CSV)",
    data=csv_data,
    file_name="fabric_gsm_strength_sample.csv",
    mime="text/csv",
    use_container_width=True
)

st.caption(
    "For meaningful predictions, replace the generated sample data with "
    "real laboratory fabric-strength measurements and retrain the model."
)
