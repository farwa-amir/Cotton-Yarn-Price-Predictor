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
.hero{padding:30px;border-radius:24px;border:1px solid #237eaa;background:linear-gradient(105deg,rgba(5,24,54,.97),rgba(5,68,99,.83));box-shadow:0 14px 40px #0005;position:relative;overflow:hidden;animation:fadeUp .8s ease both}
.hero:after{content:"";position:absolute;inset:-80% -20%;background:linear-gradient(110deg,transparent 42%,#ffffff12 50%,transparent 58%);transform:translateX(-55%);animation:shine 6s ease-in-out infinite}
.kicker{font-size:12px;letter-spacing:3px;font-weight:800;color:#4de4f2}
.hero h1{font-size:clamp(30px,4vw,48px);line-height:1.08;color:#f7fbff;margin:10px 0}
.hero h1 span{color:#36d8ed}
.hero p{color:#c4e2f7;font-size:16px}
@keyframes fadeUp{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:translateY(0)}}
@keyframes shine{0%,25%{transform:translateX(-65%)}70%,100%{transform:translateX(65%)}}
.metric{border-radius:18px;padding:18px 20px;background:linear-gradient(145deg,#0d3a65,#081f43);border:1px solid #247ca5;box-shadow:0 10px 28px #0004;animation:fadeUp .65s ease both;min-height:116px}
.metric .label{font-size:12px;color:#a8d7f0;font-weight:700;letter-spacing:1px}
.metric .value{font-size:26px;color:#f5fbff;font-weight:800;margin-top:9px}
.metric .note{font-size:11px;color:#4de2eb;margin-top:4px}
.panel{background:#071d3bd9;border:1px solid #1d628b;border-radius:20px;padding:18px 20px;margin:8px 0 16px;box-shadow:0 10px 26px #0003}
h1,h2,h3{color:#f4faff!important}
p,label{color:#d6eafa}
div.stButton>button{background:linear-gradient(90deg,#20d9df,#2996ff);color:#031a34;border:0;border-radius:13px;font-weight:800;min-height:48px;box-shadow:0 8px 25px #00bfe64d}
div.stButton>button:hover{color:#031a34;border:1px solid #b5faff;transform:translateY(-2px)}
[data-testid="stMetric"]{background:#0a2b50;border:1px solid #1b628a;padding:12px;border-radius:14px}
.stTabs [data-baseweb="tab"]{color:#cce8f9}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    d = pd.read_csv("cotton_yarn_sample.csv")
    return d.dropna(subset=["cotton_rate_pkr_per_kg","yarn_price_pkr_per_kg"])

@st.cache_resource
def fit(d):
    X=d[["cotton_rate_pkr_per_kg"]]; y=d["yarn_price_pkr_per_kg"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    m=LinearRegression().fit(Xtr,ytr)
    p=m.predict(Xte)
    return m, mean_absolute_error(yte,p), np.sqrt(mean_squared_error(yte,p)), r2_score(yte,p)

df=load_data()
model,mae,rmse,r2=fit(df)
lo=float(df.cotton_rate_pkr_per_kg.min()); hi=float(df.cotton_rate_pkr_per_kg.max())
with st.sidebar:
    st.markdown("## 🧵 COTTON YARN")
    st.caption("AI234 • TEXTILE ANALYTICS")
    st.markdown("---")
    rate=st.slider("Cotton rate (PKR/kg)",int(lo),int(hi),int(df.cotton_rate_pkr_per_kg.median()),1)
    st.markdown(f"### PKR {rate:,} / kg")
    st.caption("Move the slider to update the prediction and graph.")
    st.markdown("---")
    st.markdown("**Project**")
    st.caption("Roll No: 25TE074")
    st.caption("Model: Simple Linear Regression")
    st.caption("Dataset: 60 illustrative records")

pred=float(model.predict(pd.DataFrame({"cotton_rate_pkr_per_kg":[rate]}))[0])
st.markdown(f"""
<div class="hero">
 <div class="kicker">AI-POWERED TEXTILE ANALYTICS</div>
 <h1>Cotton Yarn <span>Price Predictor</span></h1>
 <p>Smarter estimates for textile planning — explore the prediction with an interactive dashboard.</p>
</div>""",unsafe_allow_html=True)

a,b,c=st.columns(3)
for col,label,value,note in [
 (a,"PREDICTED YARN PRICE",f"PKR {pred:,.2f}","Live estimate • changes with slider"),
 (b,"MODEL R² SCORE",f"{r2:.3f}","Test-set model fit"),
 (c,"TEST MAE",f"PKR {mae:.2f}","Mean absolute error per kg")]:
 col.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="note">{note}</div></div>',unsafe_allow_html=True)

st.write("")
left,right=st.columns([1.75,1])
with left:
 st.markdown('<div class="panel"><h3>📈 Live Prediction Graph</h3><p style="color:#9dc9e5;font-size:12px">Press Play to watch the trend line and marker animate. Hover, zoom and compare values.</p>',unsafe_allow_html=True)
 xx=np.linspace(lo,hi,50); yy=model.predict(pd.DataFrame({"cotton_rate_pkr_per_kg":xx}))
 frames=[]
 for k in range(1,26):
  n=max(2,int(50*k/25))
  frames.append(go.Frame(name=str(k),data=[
   go.Scatter(x=xx[:n],y=yy[:n],mode="lines",line=dict(color="#a47aff",width=4)),
   go.Scatter(x=[xx[min(n-1,49)]],y=[yy[min(n-1,49)]],mode="markers",marker=dict(size=15,color="#ffd16a",line=dict(color="white",width=2)))
  ]))
 fig=go.Figure()
 fig.add_trace(go.Scatter(x=df.cotton_rate_pkr_per_kg,y=df.yarn_price_pkr_per_kg,mode="markers",name="Sample data",marker=dict(size=8,color="#22d7e8",line=dict(color="#d4fbff",width=1))))
 fig.add_trace(go.Scatter(x=xx[:2],y=yy[:2],mode="lines",name="Animated trend",line=dict(color="#a47aff",width=4)))
 fig.add_trace(go.Scatter(x=[xx[1]],y=[yy[1]],mode="markers",name="Moving marker",marker=dict(size=15,color="#ffd16a",line=dict(color="white",width=2))))
 fig.add_trace(go.Scatter(x=[rate],y=[pred],mode="markers+text",name="Your prediction",text=[f"PKR {pred:,.0f}"],textposition="top center",marker=dict(size=17,color="#ff9e58",line=dict(color="white",width=2))))
 fig.frames=frames
 fig.update_layout(
  height=420,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(4,20,45,.4)",
  font=dict(color="#d9efff",family="Inter"),margin=dict(l=12,r=12,t=20,b=10),
  xaxis_title="Cotton rate (PKR/kg)",yaxis_title="Yarn price (PKR/kg)",
  xaxis=dict(gridcolor="#234563"),yaxis=dict(gridcolor="#234563"),
  legend=dict(orientation="h",y=1.12),
  updatemenus=[dict(type="buttons",showactive=False,x=1,y=1.18,xanchor="right",
   buttons=[dict(label="▶ Play animation",method="animate",args=[None,{"frame":{"duration":90,"redraw":True},"fromcurrent":True,"transition":{"duration":40}}]),
            dict(label="Ⅱ Pause",method="animate",args=[[None],{"frame":{"duration":0,"redraw":False},"mode":"immediate"}])])],
  sliders=[dict(active=0,currentvalue={"prefix":"Animation frame: "},steps=[dict(method="animate",args=[[str(k)],{"mode":"immediate","frame":{"duration":0,"redraw":True},"transition":{"duration":0}}],label=str(k)) for k in range(1,26)])]
 )
 st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":True})
 st.markdown("</div>",unsafe_allow_html=True)
with right:
 st.markdown('<div class="panel"><h3>✨ Prediction Summary</h3>',unsafe_allow_html=True)
 st.metric("Selected cotton rate",f"PKR {rate:,}/kg")
 st.metric("Estimated yarn price",f"PKR {pred:,.2f}/kg")
 st.markdown("**How it works**")
 st.markdown("1. Select cotton rate\n2. Model applies Linear Regression\n3. Estimated yarn price updates")
 st.markdown("</div>",unsafe_allow_html=True)

t1,t2,t3=st.tabs(["📋 Dataset","📊 Model Performance","ℹ️ About"])
with t1:
 st.markdown('<div class="panel">',unsafe_allow_html=True)
 st.dataframe(df.head(12),use_container_width=True,hide_index=True)
 st.caption(f"{len(df)} illustrative records")
 st.markdown("</div>",unsafe_allow_html=True)
with t2:
 st.markdown('<div class="panel">',unsafe_allow_html=True)
 q1,q2,q3=st.columns(3); q1.metric("MAE",f"{mae:.2f}"); q2.metric("RMSE",f"{rmse:.2f}"); q3.metric("R²",f"{r2:.3f}")
 st.caption("Metrics calculated on a held-out test split (20%).")
 st.markdown("</div>",unsafe_allow_html=True)
with t3:
 st.markdown('<div class="panel">',unsafe_allow_html=True)
 st.write("This AI234 project estimates cotton yarn price from cotton raw-material rate using Simple Linear Regression.")
 st.warning("The included dataset is synthetic and illustrative, not verified live market or mill data. Predictions are for educational demonstration only.")
 st.write("Actual yarn prices may also depend on yarn count, fibre quality, waste, energy, labour and market demand.")
 st.markdown("</div>",unsafe_allow_html=True)
st.markdown("---")
st.caption("AI234 • Textile Engineering • Roll No. 25TE074 | Educational prototype")
