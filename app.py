import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Cotton Yarn Price Predictor", page_icon="🧵", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:Inter,sans-serif}
.stApp{background:radial-gradient(circle at 80% 5%,#123e69 0%,transparent 27%),radial-gradient(circle at 8% 80%,#064b5a 0%,transparent 24%),linear-gradient(135deg,#04132d,#082448 55%,#04132d);color:#f3f9ff}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#061831,#0a3154);border-right:1px solid #17618b}
[data-testid="stSidebar"] *{color:#eaf7ff!important}
.hero{padding:clamp(20px,4vw,34px);border-radius:24px;border:1px solid #237eaa;background:linear-gradient(105deg,rgba(5,24,54,.97),rgba(5,68,99,.83));box-shadow:0 14px 40px #0005;animation:fadeUp .8s ease both}
.kicker{font-size:12px;letter-spacing:3px;font-weight:800;color:#4de4f2}
.hero h1{font-size:clamp(29px,5vw,48px);line-height:1.1;color:#f7fbff;margin:12px 0}
.hero h1 span{color:#36d8ed}.hero p{color:#c4e2f7;font-size:16px;margin-bottom:0}
@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
.metric{border-radius:18px;padding:18px;background:linear-gradient(145deg,#0d3a65,#081f43);border:1px solid #247ca5;box-shadow:0 10px 28px #0004;min-height:112px}
.metric .label{font-size:11px;color:#a8d7f0;font-weight:700;letter-spacing:1px}
.metric .value{font-size:clamp(21px,3vw,28px);color:#f5fbff;font-weight:800;margin-top:8px}
.metric .note{font-size:11px;color:#4de2eb;margin-top:4px}
.panel{background:#071d3bd9;border:1px solid #1d628b;border-radius:20px;padding:clamp(14px,3vw,22px);margin:12px 0 18px;box-shadow:0 10px 26px #0003}
h1,h2,h3{color:#f4faff!important}p,label{color:#d6eafa}
[data-testid="stMetric"]{background:#0a2b50;border:1px solid #1b628a;padding:12px;border-radius:14px}
.stTabs [data-baseweb="tab"]{color:#cce8f9}
footer{visibility:hidden}
@media(max-width:700px){
 .block-container{padding-left:1rem!important;padding-right:1rem!important;padding-top:1rem!important}
 .hero{border-radius:18px}
 [data-testid="stHorizontalBlock"]{gap:.65rem}
 .metric{padding:14px;min-height:100px}
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    d = pd.read_csv("cotton_yarn_sample.csv")
    return d.dropna(subset=["cotton_rate_pkr_per_kg", "yarn_price_pkr_per_kg"])

@st.cache_resource
def fit_model(data):
    X = data[["cotton_rate_pkr_per_kg"]]
    y = data["yarn_price_pkr_per_kg"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    predicted = model.predict(X_test)
    return model, mean_absolute_error(y_test, predicted), np.sqrt(mean_squared_error(y_test, predicted)), r2_score(y_test, predicted)

df = load_data()
model, mae, rmse, r2 = fit_model(df)
low = float(df.cotton_rate_pkr_per_kg.min())
high = float(df.cotton_rate_pkr_per_kg.max())
default_rate = int(df.cotton_rate_pkr_per_kg.median())

with st.sidebar:
    st.markdown("## 🧵 COTTON YARN")
    st.caption("AI234 • TEXTILE ANALYTICS")
    st.markdown("---")
    st.caption("Use the main-page slider to change the prediction.")
    st.markdown("**Project details**")
    st.caption("Roll No: 25TE074")
    st.caption("Model: Simple Linear Regression")
    st.caption(f"Dataset: {len(df)} illustrative records")

st.markdown("""
<div class="hero">
 <div class="kicker">AI-POWERED TEXTILE ANALYTICS</div>
 <h1>Cotton Yarn <span>Price Predictor</span></h1>
 <p>Estimate yarn price from cotton raw-material rate using an interactive machine-learning dashboard.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown("### 🎚️ Select Cotton Rate")
rate = st.slider("Cotton rate (PKR/kg)", min_value=int(np.floor(low)), max_value=int(np.ceil(high)), value=default_rate, step=1)
st.caption("Move the slider to update the predicted yarn price and graph instantly.")
st.markdown('</div>', unsafe_allow_html=True)

prediction = float(model.predict(pd.DataFrame({"cotton_rate_pkr_per_kg": [rate]}))[0])
a, b, c = st.columns(3)
for col, label, value, note in [
    (a, "PREDICTED YARN PRICE", f"PKR {prediction:,.2f}", "Live estimate per kg"),
    (b, "MODEL R² SCORE", f"{r2:.3f}", "Test-set model fit"),
    (c, "TEST MAE", f"PKR {mae:.2f}", "Mean absolute error per kg")
]:
    col.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="note">{note}</div></div>', unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown("### 📈 Live Prediction Graph")
st.caption("The graph updates when you change the cotton-rate slider. Use the chart toolbar to zoom or download the graph.")
x_values = np.linspace(low, high, 60)
y_values = model.predict(pd.DataFrame({"cotton_rate_pkr_per_kg": x_values}))
fig = go.Figure()
fig.add_trace(go.Scatter(x=df.cotton_rate_pkr_per_kg, y=df.yarn_price_pkr_per_kg, mode="markers", name="Sample data", marker=dict(size=8, color="#22d7e8", line=dict(color="#d4fbff", width=1), opacity=.8)))
fig.add_trace(go.Scatter(x=x_values, y=y_values, mode="lines", name="Regression trend", line=dict(color="#a47aff", width=4)))
fig.add_trace(go.Scatter(x=[rate], y=[prediction], mode="markers+text", name="Current prediction", text=[f"PKR {prediction:,.0f}"], textposition="top center", marker=dict(size=15, color="#ff9e58", line=dict(color="white", width=2))))
fig.update_layout(
    height=390,
    autosize=True,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(4,20,45,.4)",
    font=dict(color="#d9efff", family="Inter"),
    margin=dict(l=8, r=8, t=24, b=55),
    xaxis_title="Cotton rate (PKR/kg)",
    yaxis_title="Yarn price (PKR/kg)",
    xaxis=dict(gridcolor="#234563", automargin=True),
    yaxis=dict(gridcolor="#234563", automargin=True),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
    showlegend=True
)
fig.update_xaxes(tickfont=dict(size=10), title_font=dict(size=12))
fig.update_yaxes(tickfont=dict(size=10), title_font=dict(size=12))
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown("### ✨ Prediction Summary")
x, y = st.columns(2)
x.metric("Selected cotton rate", f"PKR {rate:,}/kg")
y.metric("Estimated yarn price", f"PKR {prediction:,.2f}/kg")
st.markdown("**How it works**")
st.write("1. Select a cotton raw-material rate.\n2. The Linear Regression model analyses the relationship in the sample dataset.\n3. The estimated yarn price and graph update automatically.")
st.markdown('</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📋 Dataset", "📊 Model Performance", "ℹ️ About"])
with tab1:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.dataframe(df.head(12), use_container_width=True, hide_index=True)
    st.caption(f"{len(df)} illustrative records")
    st.markdown('</div>', unsafe_allow_html=True)
with tab2:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    p1.metric("MAE", f"{mae:.2f}")
    p2.metric("RMSE", f"{rmse:.2f}")
    p3.metric("R²", f"{r2:.3f}")
    st.caption("Metrics calculated on a held-out test split (20%).")
    st.markdown('</div>', unsafe_allow_html=True)
with tab3:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.write("This AI234 project estimates cotton yarn price from cotton raw-material rate using Simple Linear Regression.")
    st.warning("The included dataset is synthetic and illustrative, not verified live market or mill data. Predictions are for educational demonstration only.")
    st.write("Actual yarn prices may also depend on yarn count, fibre quality, waste, energy, labour and market demand.")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("AI234 • Textile Engineering • Roll No. 25TE074 | Educational prototype")
