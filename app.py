import streamlit as st
import numpy as np
import joblib
import warnings
import plotly.graph_objects as go
import pandas as pd

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="FITNESS IQ",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --neon: #C8F135;
    --fire: #FF4E00;
    --dark: #080808;
    --mid:  #111111;
    --card: #181818;
    --card2:#1E1E1E;
    --border:#252525;
    --text: #EFEFEF;
    --muted:#666;
}
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--dark) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stSidebar"] { background: var(--mid) !important; border-right: 1px solid var(--border) !important; }
[data-testid="stSidebar"] * { color: var(--text) !important; }

.hero-wrap { text-align:center; padding:2rem 0 1rem; }
.hero-title { font-family:'Bebas Neue',sans-serif; font-size:5.5rem; letter-spacing:.18em; color:var(--neon); text-shadow:0 0 50px rgba(200,241,53,.45); line-height:1; margin:0; }
.hero-sub { font-size:.78rem; letter-spacing:.35em; color:var(--muted); text-transform:uppercase; margin-top:.4rem; }
.creator-badge { display:inline-block; font-family:'JetBrains Mono',monospace; font-size:.68rem; color:var(--neon); background:rgba(200,241,53,.07); border:1px solid rgba(200,241,53,.3); padding:4px 14px; border-radius:20px; margin-top:.8rem; letter-spacing:.1em; }

.sec-hdr { font-family:'Bebas Neue',sans-serif; font-size:1.25rem; letter-spacing:.15em; color:var(--text); border-left:3px solid var(--neon); padding-left:.75rem; margin:1.5rem 0 1rem; }

.card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:1.1rem 1.4rem; position:relative; overflow:hidden; }
.card::before { content:''; position:absolute; top:0;left:0;right:0; height:2px; background:linear-gradient(90deg,var(--neon),transparent); }
.card-fire::before { background:linear-gradient(90deg,#FF4E00,transparent); }
.card-lbl { font-size:.65rem; letter-spacing:.2em; text-transform:uppercase; color:var(--muted); margin-bottom:.25rem; }
.card-val { font-family:'Bebas Neue',sans-serif; font-size:2.4rem; color:var(--neon); line-height:1; }
.card-unit { font-size:.7rem; color:var(--muted); }

.result-box { background:linear-gradient(135deg,#0d1f00 0%,#162b00 100%); border:2px solid var(--neon); border-radius:18px; padding:2rem 2.5rem; text-align:center; box-shadow:0 0 70px rgba(200,241,53,.18); margin:1.2rem 0; }
.result-lbl { font-size:.7rem; letter-spacing:.3em; color:rgba(200,241,53,.55); text-transform:uppercase; margin-bottom:.4rem; }
.result-val { font-family:'Bebas Neue',sans-serif; font-size:5.5rem; color:var(--neon); text-shadow:0 0 35px rgba(200,241,53,.55); line-height:1; }
.result-unit { color:rgba(200,241,53,.45); font-size:.9rem; letter-spacing:.2em; }

.stat-grid { display:grid; grid-template-columns:1fr 1fr; gap:.75rem; margin-bottom:1.2rem; }
.stat-item { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:.85rem 1rem; text-align:center; }
.stat-val { font-family:'JetBrains Mono',monospace; font-size:1.3rem; font-weight:600; color:var(--neon); }
.stat-lbl { font-size:.6rem; color:var(--muted); text-transform:uppercase; letter-spacing:.15em; margin-top:.15rem; }

.bmi-bar { height:8px; border-radius:4px; margin:.8rem 0; background:linear-gradient(90deg,#5DADE2,#2ECC71 33%,#F39C12 66%,#E74C3C); position:relative; }
.bmi-dot { position:absolute; top:-4px; width:16px; height:16px; background:#fff; border-radius:50%; transform:translateX(-50%); box-shadow:0 0 10px rgba(255,255,255,.6); }
.eq-card { background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:.9rem .8rem; text-align:center; }
.feat-bar-bg { background:#222; border-radius:3px; height:5px; }
.feat-bar-fill { height:5px; border-radius:3px; background:linear-gradient(90deg,#C8F135,#7db800); }

div[data-testid="stSlider"] label, div[data-testid="stSelectbox"] label {
    font-family:'DM Sans',sans-serif !important; font-size:.72rem !important;
    font-weight:500 !important; letter-spacing:.08em !important;
    text-transform:uppercase !important; color:#999 !important;
}
.stButton > button {
    width:100%; background:var(--neon) !important; color:#080808 !important;
    border:none !important; border-radius:10px !important;
    font-family:'Bebas Neue',sans-serif !important; font-size:1.35rem !important;
    letter-spacing:.2em !important; padding:.75rem !important;
    box-shadow:0 4px 24px rgba(200,241,53,.3) !important;
}
.stButton > button:hover { background:#d4ff33 !important; transform:translateY(-1px) !important; }
#MainMenu, footer, header { visibility:hidden; }
div[data-testid="stTabs"] button { font-family:'DM Sans',sans-serif !important; font-size:.78rem !important; text-transform:uppercase !important; color:#888 !important; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:var(--neon) !important; border-bottom:2px solid var(--neon) !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        return joblib.load("linear_model.pkl")
    except:
        return None

model = load_model()

FEAT_MEANS = np.array([38, 0.5, 73.8, 1.72, 179, 144, 62, 1.2, 25.0, 2.6, 4, 2, 24.9, 0.25, 0.25, 0.25, 0.25])
FEAT_STDS  = np.array([14, 0.5, 21.0, 0.11,  14,  20,  9, 0.45, 9.0, 0.6, 1, 0.8, 5.8, 0.43, 0.43, 0.43, 0.43])
FEATURE_LABELS = ["Age","Gender","Weight","Height","Max BPM","Avg BPM","Resting BPM",
                  "Session Duration","Fat %","Water Intake","Workout Freq","Experience",
                  "BMI","Cardio","HIIT","Strength","Yoga"]

def predict_calories(age, gender_enc, weight, height, max_bpm, avg_bpm, resting_bpm,
                     session, fat_pct, water, freq, exp_enc, bmi,
                     is_cardio, is_hiit, is_strength, is_yoga):
    x = np.array([age, gender_enc, weight, height, max_bpm, avg_bpm, resting_bpm,
                  session, fat_pct, water, freq, exp_enc, bmi,
                  is_cardio, is_hiit, is_strength, is_yoga], dtype=float)
    x_scaled = (x - FEAT_MEANS) / FEAT_STDS
    return float(model.predict(x_scaled.reshape(1, -1))[0])

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#EFEFEF', family='DM Sans'),
    margin=dict(l=20, r=20, t=40, b=20),
)

# ── Sidebar ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="font-family:\'Bebas Neue\',sans-serif;font-size:1.6rem;letter-spacing:.15em;color:#C8F135;margin-bottom:.5rem;">MODEL INFO</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="stat-grid">
        <div class="stat-item"><div class="stat-val">98%</div><div class="stat-lbl">R² Score</div></div>
        <div class="stat-item"><div class="stat-val">LR</div><div class="stat-lbl">Algorithm</div></div>
        <div class="stat-item"><div class="stat-val">17</div><div class="stat-lbl">Features</div></div>
        <div class="stat-item"><div class="stat-val">~15</div><div class="stat-lbl">MAE (kcal)</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr" style="font-size:1rem;">FEATURE IMPORTANCE</div>', unsafe_allow_html=True)
    for name, pct in [("Session Duration",92),("Avg BPM",78),("Weight",61),("Max BPM",55),("Workout Type",43),("Age",38)]:
        st.markdown(f"""
        <div style="margin-bottom:.6rem;">
          <div style="display:flex;justify-content:space-between;font-size:.7rem;color:#aaa;margin-bottom:3px;">
            <span>{name}</span><span style="color:#C8F135;">{pct}%</span>
          </div>
          <div class="feat-bar-bg"><div class="feat-bar-fill" style="width:{pct}%;"></div></div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<br><div style="font-size:.65rem;color:#444;text-align:center;border-top:1px solid #1E1E1E;padding-top:1rem;">Linear Regression · sklearn · joblib<br>Dataset: Gym Members Exercise Tracking<br><span style="color:#C8F135;">Built by Manshi Yadav</span></div>', unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
  <div class="hero-title">FITNESS IQ</div>
  <div class="hero-sub">Calorie Burn Intelligence Engine</div>
  <div class="creator-badge">⚡ Built by Manshi Yadav</div>
</div>
<hr style="border:1px solid #1A1A1A;margin:.5rem 0 2rem">
""", unsafe_allow_html=True)

# ── Input + Result Layout ─────────────────────────────────────────────────────────
left, right = st.columns([1.45, 1], gap="large")

with left:
    st.markdown('<div class="sec-hdr">BODY METRICS</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        age    = st.slider("Age (years)", 15, 80, 30)
        weight = st.slider("Weight (kg)", 30.0, 150.0, 70.0, 0.5)
    with c2:
        gender = st.selectbox("Gender", ["Male", "Female"])
        height = st.slider("Height (m)", 1.40, 2.20, 1.70, 0.01)
    bmi = round(weight / (height ** 2), 2)
    fat_pct = st.slider("Body Fat Percentage (%)", 5.0, 50.0, 20.0, 0.5)

    st.markdown('<div class="sec-hdr">HEART RATE</div>', unsafe_allow_html=True)
    h1, h2, h3 = st.columns(3)
    with h1: max_bpm     = st.slider("Max BPM", 120, 220, 185)
    with h2: avg_bpm     = st.slider("Avg BPM",  80, 200, 145)
    with h3: resting_bpm = st.slider("Resting BPM", 40, 100, 65)

    st.markdown('<div class="sec-hdr">WORKOUT DETAILS</div>', unsafe_allow_html=True)
    w1, w2 = st.columns(2)
    with w1:
        workout_type     = st.selectbox("Workout Type", ["Cardio","HIIT","Strength","Yoga"])
        session_duration = st.slider("Session Duration (hrs)", 0.25, 3.0, 1.0, 0.05)
    with w2:
        workout_freq = st.slider("Frequency (days/week)", 1, 7, 4)
        water_intake = st.slider("Water Intake (liters)", 0.5, 5.0, 2.5, 0.1)
        experience   = st.selectbox("Experience Level", [("Beginner",1),("Intermediate",2),("Advanced",3)], format_func=lambda x: x[0])

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡  PREDICT CALORIES BURNED")

# ── Derived values ────────────────────────────────────────────────────────────────
gender_enc  = 0 if gender == "Male" else 1
exp_enc     = experience[1]
is_cardio   = 1 if workout_type == "Cardio"   else 0
is_hiit     = 1 if workout_type == "HIIT"     else 0
is_strength = 1 if workout_type == "Strength" else 0
is_yoga     = 1 if workout_type == "Yoga"     else 0
bmi_cat     = "Underweight" if bmi<18.5 else "Normal" if bmi<25 else "Overweight" if bmi<30 else "Obese"
bmi_color   = "#5DADE2" if bmi<18.5 else "#2ECC71" if bmi<25 else "#F39C12" if bmi<30 else "#E74C3C"
bmi_pos     = min(max((bmi-10)/35*100, 2), 98)
hr_zone     = "🔥 Peak" if avg_bpm>170 else "💪 Hard" if avg_bpm>150 else "🏃 Moderate" if avg_bpm>120 else "🚶 Light"
hr_col      = "#E74C3C" if avg_bpm>170 else "#E67E22" if avg_bpm>150 else "#F39C12" if avg_bpm>120 else "#5DADE2"

with right:
    st.markdown('<div class="sec-hdr">LIVE METRICS</div>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f'<div class="card"><div class="card-lbl">BMI (Auto-calc)</div><div class="card-val">{bmi}</div><div class="card-unit">kg/m²</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="card card-fire"><div class="card-lbl">HR Zone</div><div class="card-val" style="color:{hr_col};font-size:1.6rem;">{hr_zone}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="card" style="margin-bottom:1rem;">
      <div class="card-lbl">BMI Classification</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:1.8rem;color:{bmi_color};">{bmi_cat}</div>
      <div class="bmi-bar"><div class="bmi-dot" style="left:{bmi_pos}%;"></div></div>
      <div style="display:flex;justify-content:space-between;font-size:.58rem;color:#444;">
        <span>Underweight</span><span>Normal</span><span>Overweight</span><span>Obese</span>
      </div>
    </div>""", unsafe_allow_html=True)

    if predict_btn and model:
        pred = predict_calories(age, gender_enc, weight, height, max_bpm, avg_bpm, resting_bpm,
                                session_duration, fat_pct, water_intake, workout_freq, exp_enc, bmi,
                                is_cardio, is_hiit, is_strength, is_yoga)
        pred = max(100, pred)
        st.session_state['pred'] = pred

    if 'pred' in st.session_state:
        pred = st.session_state['pred']
        intensity, i_col = (
            ("EXTREME BURN 🔥","#E74C3C") if pred>1100 else
            ("HIGH BURN 🔥","#E67E22")    if pred>800  else
            ("MODERATE BURN","#F39C12")   if pred>500  else
            ("LIGHT BURN","#5DADE2")
        )
        st.markdown(f"""
        <div class="result-box">
          <div class="result-lbl">Predicted Calories Burned</div>
          <div class="result-val">{int(pred):,}</div>
          <div class="result-unit">KCAL / SESSION</div>
          <div style="margin-top:.8rem;font-size:.8rem;letter-spacing:.15em;font-weight:600;color:{i_col};">{intensity}</div>
        </div>""", unsafe_allow_html=True)

        eq1, eq2, eq3 = st.columns(3)
        for col, icon, val, lbl in [
            (eq1,"🍕",f"{round(pred/285,1)}","Pizza slices"),
            (eq2,"🚶",f"{round(pred/60,1)} km","Walking dist."),
            (eq3,"🏃",f"{int(pred/11)} min","Running time"),
        ]:
            with col:
                st.markdown(f'<div class="eq-card"><div style="font-size:1.4rem;">{icon}</div><div class="stat-val" style="font-size:1rem;">{val}</div><div class="stat-lbl">{lbl}</div></div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center;padding:3rem 1rem;border:1px dashed #222;border-radius:16px;margin-top:1rem;">
          <div style="font-size:3rem;margin-bottom:.8rem;">⚡</div>
          <div style="font-family:'Bebas Neue',sans-serif;font-size:1.3rem;color:#333;letter-spacing:.15em;">AWAITING INPUT</div>
          <div style="font-size:.72rem;color:#2A2A2A;margin-top:.4rem;">Fill metrics and hit Predict</div>
        </div>""", unsafe_allow_html=True)

# ── Analytics ─────────────────────────────────────────────────────────────────────
st.markdown("<hr style='border:1px solid #1A1A1A;margin:2rem 0 1.5rem'>", unsafe_allow_html=True)
st.markdown('<div class="sec-hdr" style="font-size:1.4rem;">ANALYTICS DASHBOARD</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📊  Feature Contribution", "🔥  Calorie Zones", "📈  Session Analysis", "🧬  Body Profile"])

with tab1:
    coefs      = model.coef_
    raw        = np.array([age, gender_enc, weight, height, max_bpm, avg_bpm, resting_bpm,
                           session_duration, fat_pct, water_intake, workout_freq, exp_enc, bmi,
                           is_cardio, is_hiit, is_strength, is_yoga], dtype=float)
    scaled     = (raw - FEAT_MEANS) / FEAT_STDS
    contrib    = coefs * scaled
    idx        = np.argsort(np.abs(contrib))[::-1][:10]
    colors     = ['#C8F135' if contrib[i]>0 else '#FF4E00' for i in idx]
    fig1 = go.Figure(go.Bar(
        x=[contrib[i] for i in idx], y=[FEATURE_LABELS[i] for i in idx],
        orientation='h', marker_color=colors, marker_line_width=0,
        text=[f"{contrib[i]:+.1f}" for i in idx], textposition='outside',
        textfont=dict(color='#999', size=11),
    ))
    fig1.update_layout(**PLOTLY_LAYOUT,
        title=dict(text="Feature Contribution to Prediction (kcal)", font=dict(size=14, color='#C8F135')),
        xaxis=dict(gridcolor='#1A1A1A', zeroline=True, zerolinecolor='#333', title="Calorie Impact"),
        yaxis=dict(gridcolor='#1A1A1A'), height=380)
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown('<div style="font-size:.68rem;color:#444;text-align:center;">Green = increases · Red = decreases calories burned</div>', unsafe_allow_html=True)

with tab2:
    pred_val = st.session_state.get('pred', 0)
    fig2 = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pred_val,
        delta={'reference':700,'valueformat':'.0f','increasing':{'color':'#C8F135'},'decreasing':{'color':'#FF4E00'}},
        number={'suffix':' kcal','font':{'size':40,'color':'#C8F135','family':'Bebas Neue'}},
        gauge={
            'axis':{'range':[0,1500],'tickcolor':'#444','tickfont':{'color':'#666','size':10}},
            'bar':{'color':'#C8F135','thickness':0.25},
            'bgcolor':'rgba(0,0,0,0)', 'borderwidth':0,
            'steps':[
                {'range':[0,400],  'color':'rgba(93,173,226,.15)'},
                {'range':[400,700],'color':'rgba(243,156,18,.15)'},
                {'range':[700,1000],'color':'rgba(230,126,34,.15)'},
                {'range':[1000,1500],'color':'rgba(231,76,60,.15)'},
            ],
            'threshold':{'line':{'color':'#C8F135','width':3},'value':pred_val},
        },
        title={'text':"Predicted Burn",'font':{'color':'#888','size':13}},
    ))
    fig2.update_layout(**PLOTLY_LAYOUT, height=320)
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    durations = np.arange(0.25, 3.01, 0.25)
    preds_dur = [max(0, predict_calories(age, gender_enc, weight, height, max_bpm, avg_bpm, resting_bpm,
                                          d, fat_pct, water_intake, workout_freq, exp_enc, bmi,
                                          is_cardio, is_hiit, is_strength, is_yoga)) for d in durations]
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=list(durations), y=preds_dur, mode='lines+markers',
        line=dict(color='#C8F135', width=3),
        marker=dict(color='#C8F135', size=7, line=dict(color='#080808', width=2)),
        fill='tozeroy', fillcolor='rgba(200,241,53,0.07)',
    ))
    if 'pred' in st.session_state:
        fig4.add_vline(x=session_duration, line_color='#FF4E00', line_dash='dash', line_width=2)
        fig4.add_annotation(x=session_duration, y=st.session_state['pred'],
                            text=f"  You: {int(st.session_state['pred'])} kcal",
                            showarrow=False, font=dict(color='#FF4E00', size=11), xanchor='left')
    fig4.update_layout(**PLOTLY_LAYOUT,
        title=dict(text="Calories Burned vs Session Duration", font=dict(size=14, color='#C8F135')),
        xaxis=dict(title="Duration (hours)", gridcolor='#1A1A1A'),
        yaxis=dict(title="Calories (kcal)", gridcolor='#1A1A1A'), height=320)
    st.plotly_chart(fig4, use_container_width=True)

    wt_names = ["Cardio","HIIT","Strength","Yoga"]
    wt_encs  = [(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)]
    wt_preds = [max(0, predict_calories(age, gender_enc, weight, height, max_bpm, avg_bpm, resting_bpm,
                                         session_duration, fat_pct, water_intake, workout_freq, exp_enc, bmi, *enc))
                for enc in wt_encs]
    fig5 = go.Figure(go.Bar(
        x=wt_names, y=wt_preds,
        marker_color=['#C8F135' if wt==workout_type else '#2A2A2A' for wt in wt_names],
        marker_line_color=['#C8F135' if wt==workout_type else '#333' for wt in wt_names],
        marker_line_width=2,
        text=[f"{int(p)} kcal" for p in wt_preds], textposition='outside',
        textfont=dict(color='#888', size=11),
    ))
    fig5.update_layout(**PLOTLY_LAYOUT,
        title=dict(text="Calorie Burn by Workout Type", font=dict(size=14, color='#C8F135')),
        xaxis=dict(gridcolor='#1A1A1A'), yaxis=dict(gridcolor='#1A1A1A', title='kcal'), height=280)
    st.plotly_chart(fig5, use_container_width=True)

with tab4:
    values = [
        (session_duration/3.0)*100,
        ((avg_bpm-80)/120)*100,
        max(0, 100-fat_pct*1.5),
        (max_bpm/220)*100,
        (water_intake/5.0)*100,
        (exp_enc/3)*100,
    ]
    categories = ['Session Duration','Heart Rate','Body Composition','Workout Intensity','Hydration','Experience']
    fig6 = go.Figure(go.Scatterpolar(
        r=values+[values[0]], theta=categories+[categories[0]],
        fill='toself', fillcolor='rgba(200,241,53,0.12)',
        line=dict(color='#C8F135', width=2),
        marker=dict(color='#C8F135', size=6),
    ))
    fig6.update_layout(**PLOTLY_LAYOUT,
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            radialaxis=dict(visible=True, range=[0,100], gridcolor='#222', tickfont=dict(color='#444', size=9)),
            angularaxis=dict(gridcolor='#222', tickfont=dict(color='#aaa', size=11)),
        ),
        showlegend=False,
        title=dict(text="Your Fitness Profile Radar", font=dict(size=14, color='#C8F135')),
        height=400)
    st.plotly_chart(fig6, use_container_width=True)

    s1, s2, s3, s4 = st.columns(4)
    for col, icon, lbl, val in [
        (s1,"🎯","Calories/Week",f"{int(st.session_state.get('pred',700)*workout_freq):,} kcal"),
        (s2,"💧","Hydration",f"{water_intake}L / day"),
        (s3,"📅","Weekly Volume",f"{round(session_duration*workout_freq,1)} hrs"),
        (s4,"🏋️","Level",experience[0]),
    ]:
        with col:
            st.markdown(f'<div class="eq-card"><div style="font-size:1.4rem;">{icon}</div><div class="stat-val" style="font-size:.95rem;">{val}</div><div class="stat-lbl">{lbl}</div></div>', unsafe_allow_html=True)

st.markdown('<hr style="border:1px solid #141414;margin:2rem 0 1rem"><div style="text-align:center;font-size:.68rem;color:#2A2A2A;">FITNESS IQ · Linear Regression · R² = 0.980 · <span style="color:#444;">Developed by <span style="color:#C8F135;">Manshi Yadav</span></span></div>', unsafe_allow_html=True)