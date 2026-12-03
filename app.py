import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Cotton Yarn Price Predictor", page_icon="🧵", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("cotton_yarn_sample.csv")

@st.cache_resource
def train_model(data):
    X = data[["cotton_rate_pkr_per_kg"]]
    y = data["yarn_price_pkr_per_kg"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
        "r2": r2_score(y_test, predictions),
    }
    return model, metrics

st.title("🧵 Cotton Yarn Price Predictor")
st.caption("AI234 | Textile Engineering | Roll No. 25TE074")
st.write(
    "Estimate an illustrative cotton yarn price from the cotton raw-material "
    "rate using a simple Linear Regression machine-learning model."
)

data = load_data()
model, metrics = train_model(data)

with st.sidebar:
    st.header("Enter Cotton Rate")
    minimum = float(data["cotton_rate_pkr_per_kg"].min())
    maximum = float(data["cotton_rate_pkr_per_kg"].max())
    cotton_rate = st.number_input(
        "Cotton rate (PKR per kg)",
        min_value=0.0,
        value=float(round(data["cotton_rate_pkr_per_kg"].median(), 2)),
        step=5.0,
    )
    predict_button = st.button("Predict Yarn Price", type="primary", use_container_width=True)
    st.info(f"Sample training range: PKR {minimum:.0f}–{maximum:.0f} per kg")

prediction = float(model.predict(pd.DataFrame({
    "cotton_rate_pkr_per_kg": [cotton_rate]
}))[0])

col1, col2, col3 = st.columns(3)
col1.metric("Estimated yarn price", f"PKR {prediction:,.2f}/kg")
col2.metric("Model R² score", f"{metrics['r2']:.3f}")
col3.metric("Test MAE", f"PKR {metrics['mae']:.2f}/kg")

if cotton_rate < minimum or cotton_rate > maximum:
    st.warning(
        "This cotton rate is outside the sample dataset range. "
        "The prediction is an extrapolation and may be less reliable."
    )
else:
    st.success("Prediction calculated within the sample dataset range.")

st.subheader("Cotton Rate vs. Yarn Price")
fig, ax = plt.subplots()
ax.scatter(
    data["cotton_rate_pkr_per_kg"],
    data["yarn_price_pkr_per_kg"],
    label="Sample data"
)
x_line = np.linspace(data["cotton_rate_pkr_per_kg"].min(),
                     data["cotton_rate_pkr_per_kg"].max(), 100)
y_line = model.predict(pd.DataFrame({"cotton_rate_pkr_per_kg": x_line}))
ax.plot(x_line, y_line, label="Linear Regression")
ax.set_xlabel("Cotton rate (PKR/kg)")
ax.set_ylabel("Yarn price (PKR/kg)")
ax.legend()
ax.grid(True, alpha=0.25)
st.pyplot(fig)

with st.expander("View sample dataset"):
    st.dataframe(data, use_container_width=True)

with st.expander("How does this prediction work?"):
    st.write(
        "The app uses one input feature: cotton raw-material rate (PKR/kg). "
        "A Linear Regression model learns the relationship between cotton rate "
        "and yarn price from the sample CSV, then estimates a yarn price for "
        "the entered cotton rate."
    )

st.subheader("Model Evaluation")
st.write(f"- Mean Absolute Error (MAE): PKR {metrics['mae']:.2f}/kg")
st.write(f"- Root Mean Squared Error (RMSE): PKR {metrics['rmse']:.2f}/kg")
st.write(f"- R² score: {metrics['r2']:.3f}")

st.markdown("---")
st.subheader("Limitations & Responsible Use")
st.write(
    "This project uses an AI-generated illustrative sample dataset, not verified "
    "mill or live market records. Predictions are educational estimates only. "
    "Real yarn prices also depend on yarn count, fiber quality, waste, spinning "
    "cost, energy, labor, demand, and market conditions. The model may contain "
    "sampling bias and should not be used alone for commercial pricing decisions. "
    "Do not upload confidential company data."
)
