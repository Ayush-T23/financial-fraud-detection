"""
Amdox Technologies — Financial Fraud Detection Dashboard
Run with: streamlit run app.py

Required files in the same directory:
- creditcard_cleaned.csv
- fraud_model.pkl
- scaler.pkl
- model_columns.pkl
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import train_test_split

# ── Amdox Brand Colors ──────────────────────────────────────────────
ORANGE      = "#F47920"   # primary accent
DARK_BG     = "#0D0D0D"   # near-black background
CARD_BG     = "#1A1A1A"   # slightly lighter card bg
NAVY        = "#12243A"   # deep navy for charts
WHITE       = "#FFFFFF"
GREY        = "#888888"
LIGHT_GREY  = "#CCCCCC"

# ── matplotlib theme ────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  CARD_BG,
    "axes.facecolor":    CARD_BG,
    "axes.edgecolor":    GREY,
    "axes.labelcolor":   LIGHT_GREY,
    "xtick.color":       LIGHT_GREY,
    "ytick.color":       LIGHT_GREY,
    "text.color":        WHITE,
    "grid.color":        "#2A2A2A",
    "grid.linestyle":    "--",
    "figure.figsize":    (9, 5),
})

# ── Page config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Amdox | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS (Amdox dark theme) ───────────────────────────────────
st.markdown(f"""
<style>
/* Global background */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: {DARK_BG};
    color: {WHITE};
}}
[data-testid="stSidebar"] {{
    background-color: {CARD_BG};
    border-right: 1px solid #2A2A2A;
}}
/* Sidebar radio labels */
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p {{
    color: {LIGHT_GREY} !important;
}}
/* Metric cards */
[data-testid="stMetric"] {{
    background-color: {CARD_BG};
    border: 1px solid #2A2A2A;
    border-top: 3px solid {ORANGE};
    border-radius: 6px;
    padding: 12px 16px;
}}
[data-testid="stMetricLabel"] {{ color: {GREY} !important; font-size: 0.78rem; }}
[data-testid="stMetricValue"] {{ color: {ORANGE} !important; font-size: 1.6rem; font-weight: 700; }}
/* Buttons */
.stButton > button {{
    background-color: {ORANGE};
    color: {WHITE};
    border: none;
    border-radius: 4px;
    font-weight: 600;
}}
.stButton > button:hover {{ background-color: #d4661a; }}
/* Tabs */
[data-testid="stTabs"] button {{
    color: {LIGHT_GREY} !important;
}}
[data-testid="stTabs"] button[aria-selected="true"] {{
    color: {ORANGE} !important;
    border-bottom: 2px solid {ORANGE} !important;
}}
/* Headers */
h1, h2, h3 {{ color: {WHITE} !important; }}
/* Selectbox / inputs */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] input {{
    background-color: #222 !important;
    color: {WHITE} !important;
    border: 1px solid #333 !important;
}}
/* Divider */
hr {{ border-color: #2A2A2A; }}
/* Caption */
.stCaption {{ color: {GREY} !important; }}
/* DataFrames */
[data-testid="stDataFrame"] {{ background-color: {CARD_BG}; }}
/* Alert boxes */
[data-testid="stAlert"] {{ border-radius: 6px; }}
</style>
""", unsafe_allow_html=True)

# ── Loaders ─────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("creditcard_cleaned.csv")

@st.cache_resource
def load_artifacts():
    model   = joblib.load("fraud_model.pkl")
    scalers = joblib.load("scaler.pkl")
    columns = joblib.load("model_columns.pkl")
    return model, scalers, columns

@st.cache_data
def get_test_results(_model, _scalers, columns, df):
    df2 = df.copy()
    df2["Amount_scaled"] = _scalers["amount_scaler"].transform(df2[["Amount"]])
    df2["Time_scaled"]   = _scalers["time_scaler"].transform(df2[["Time"]])
    df2 = df2.drop(["Time", "Amount"], axis=1)
    X, y = df2[columns], df2["Class"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    probs = _model.predict_proba(X_test)[:, 1]
    preds = _model.predict(X_test)
    return X_test, y_test, preds, probs

# ── Load ─────────────────────────────────────────────────────────────
try:
    df                     = load_data()
    model, scalers, columns = load_artifacts()
    ok = True
except FileNotFoundError as e:
    ok = False; err = str(e)

# ── Sidebar ──────────────────────────────────────────────────────────
st.sidebar.markdown(f"""
<div style='text-align:center; padding: 10px 0 18px 0;'>
  <span style='font-size:1.6rem; font-weight:800; color:{ORANGE};'>AMDOX</span>
  <span style='font-size:1.6rem; font-weight:300; color:{WHITE};'> Technologies</span><br>
  <span style='font-size:0.72rem; color:{GREY}; letter-spacing:2px;'>FRAUD DETECTION SYSTEM</span>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Exploratory Data Analysis", "Model Performance", "Live Prediction"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"<p style='color:{GREY}; font-size:0.72rem;'>Dataset: ULB Credit Card Fraud<br>Model: XGBoost + SMOTE<br>Project: AMX-DS-2026</p>", unsafe_allow_html=True)

if not ok:
    st.error(f"Missing file: {err}\nPlace all .pkl files and creditcard_cleaned.csv alongside app.py")
    st.stop()

# ════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown(f"<h1 style='color:{ORANGE};'>🛡️ Financial Fraud Detection Dashboard</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:{LIGHT_GREY};'>Real-time fraud visualization, model analytics, and transaction scoring — built by Amdox Technologies.</p>", unsafe_allow_html=True)
    st.markdown("---")

    total     = len(df)
    fraud     = int(df["Class"].sum())
    legit     = total - fraud
    fraud_pct = fraud / total * 100
    avg_amt   = df[df["Class"] == 1]["Amount"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraudulent", f"{fraud:,}")
    c3.metric("Fraud Rate", f"{fraud_pct:.3f}%")
    c4.metric("Avg Fraud Amount", f"${avg_amt:,.2f}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"<h3 style='color:{WHITE};'>Transaction Class Split</h3>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(["Legitimate", "Fraud"], [legit, fraud],
                      color=[NAVY, ORANGE], edgecolor=GREY, linewidth=0.5)
        ax.set_yscale("log")
        ax.set_ylabel("Count (log scale)")
        ax.set_title("Class Distribution", color=WHITE)
        for bar, val in zip(bars, [legit, fraud]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.2,
                    f"{val:,}", ha="center", va="bottom", color=WHITE, fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown(f"<h3 style='color:{WHITE};'>Project Pipeline</h3>", unsafe_allow_html=True)
        st.markdown(f"""
<div style='background:{CARD_BG}; border:1px solid #2A2A2A; border-radius:8px; padding:18px;'>

<p style='color:{ORANGE}; font-weight:700; margin:0 0 4px 0;'>✅ Stage 1 — Data Cleaning & EDA</p>
<p style='color:{GREY}; font-size:0.82rem; margin:0 0 14px 16px;'>01_Data_Cleaning_EDA.ipynb</p>

<p style='color:{ORANGE}; font-weight:700; margin:0 0 4px 0;'>✅ Stage 2 — Model Building</p>
<p style='color:{GREY}; font-size:0.82rem; margin:0 0 14px 16px;'>02_Model_Building.ipynb · XGBoost + SMOTE</p>

<p style='color:{ORANGE}; font-weight:700; margin:0 0 4px 0;'>▶ Stage 3 — Dashboard (You are here)</p>
<p style='color:{GREY}; font-size:0.82rem; margin:0 0 0 16px;'>app.py · Streamlit · Amdox Brand</p>

</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"<h3 style='color:{WHITE};'>Why Not Accuracy?</h3>", unsafe_allow_html=True)
    st.markdown(f"""
<div style='background:{CARD_BG}; border-left: 4px solid {ORANGE}; padding: 14px 18px; border-radius:4px;'>
<p style='color:{LIGHT_GREY}; margin:0;'>
A model that predicts <b style='color:{WHITE};'>"Legitimate"</b> for every single transaction would score
<b style='color:{ORANGE};'>99.83% accuracy</b> while catching <b style='color:{WHITE};'>zero fraud</b>.
This dashboard evaluates the model using <b style='color:{ORANGE};'>ROC-AUC, PR-AUC, Recall, and Precision</b> —
the metrics that actually matter when fraud cases are only 0.17% of the data.
</p>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ════════════════════════════════════════════════════════════════════
elif page == "Exploratory Data Analysis":
    st.markdown(f"<h1 style='color:{ORANGE};'>📊 Exploratory Data Analysis</h1>", unsafe_allow_html=True)
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["💰 Amount Analysis", "⏱️ Time Analysis", "🔗 Feature Correlation"])

    with tab1:
        st.markdown(f"<h3 style='color:{WHITE};'>Transaction Amount by Class</h3>", unsafe_allow_html=True)
        max_amt = st.slider("Cap display at ($)", 100, 5000, 2000, step=100)

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df[(df["Class"]==0) & (df["Amount"]<=max_amt)]["Amount"],
                    bins=50, color=NAVY, edgecolor=GREY, linewidth=0.3)
            ax.set_title("Legitimate Transactions", color=WHITE)
            ax.set_xlabel("Amount ($)")
            ax.set_ylabel("Count")
            fig.tight_layout(); st.pyplot(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df[(df["Class"]==1) & (df["Amount"]<=max_amt)]["Amount"],
                    bins=50, color=ORANGE, edgecolor=GREY, linewidth=0.3)
            ax.set_title("Fraudulent Transactions", color=WHITE)
            ax.set_xlabel("Amount ($)")
            ax.set_ylabel("Count")
            fig.tight_layout(); st.pyplot(fig)

        st.markdown("---")
        c1, c2 = st.columns(2)
        c1.markdown(f"<p style='color:{ORANGE}; font-weight:600;'>Legitimate — Amount Stats</p>", unsafe_allow_html=True)
        c1.dataframe(df[df["Class"]==0]["Amount"].describe().rename("Legitimate"), use_container_width=True)
        c2.markdown(f"<p style='color:{ORANGE}; font-weight:600;'>Fraud — Amount Stats</p>", unsafe_allow_html=True)
        c2.dataframe(df[df["Class"]==1]["Amount"].describe().rename("Fraud"), use_container_width=True)

    with tab2:
        st.markdown(f"<h3 style='color:{WHITE};'>Transaction Volume Over Time</h3>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.hist(df[df["Class"]==0]["Time"], bins=48, alpha=0.7, color=NAVY,   label="Legitimate", edgecolor="none")
        ax.hist(df[df["Class"]==1]["Time"], bins=48, alpha=0.9, color=ORANGE, label="Fraud",      edgecolor="none")
        ax.set_xlabel("Time (seconds since first transaction)")
        ax.set_ylabel("Count")
        ax.set_title("Fraud vs Legitimate — Volume Over Time", color=WHITE)
        ax.legend(facecolor=CARD_BG, labelcolor=WHITE)
        fig.tight_layout(); st.pyplot(fig)
        st.caption(f"Dataset spans ~{round(df['Time'].max()/3600, 0):.0f} hours. Fraud does not cluster strongly by time of day.")

    with tab3:
        st.markdown(f"<h3 style='color:{WHITE};'>Feature Correlation with Fraud</h3>", unsafe_allow_html=True)
        corr = df.corr()["Class"].drop("Class").sort_values()
        colors = [ORANGE if v < 0 else "#4C72B0" for v in corr.values]

        fig, ax = plt.subplots(figsize=(8, 11))
        ax.barh(corr.index, corr.values, color=colors)
        ax.axvline(0, color=WHITE, linewidth=0.8)
        ax.set_title("Correlation of Each Feature with Fraud Class", color=WHITE)
        neg_patch = mpatches.Patch(color=ORANGE, label="Negative correlation")
        pos_patch = mpatches.Patch(color="#4C72B0", label="Positive correlation")
        ax.legend(handles=[neg_patch, pos_patch], facecolor=CARD_BG, labelcolor=WHITE)
        fig.tight_layout(); st.pyplot(fig)

        st.markdown("---")
        top4 = corr.abs().sort_values(ascending=False).head(4).index.tolist()
        st.markdown(f"<h3 style='color:{WHITE};'>Top 4 Most Discriminating Features</h3>", unsafe_allow_html=True)
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for ax, feat in zip(axes.flatten(), top4):
            ax.hist(df[df["Class"]==0][feat], bins=60, alpha=0.5, color=NAVY,   label="Legitimate", density=True)
            ax.hist(df[df["Class"]==1][feat], bins=60, alpha=0.7, color=ORANGE, label="Fraud",      density=True)
            ax.set_title(f"Distribution of {feat}", color=WHITE)
            ax.legend(facecolor=CARD_BG, labelcolor=WHITE, fontsize=8)
        fig.tight_layout(); st.pyplot(fig)

# ════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════
elif page == "Model Performance":
    st.markdown(f"<h1 style='color:{ORANGE};'>📈 Model Performance</h1>", unsafe_allow_html=True)
    st.caption("Metrics computed on the held-out test set (20%, stratified, same split as 02_Model_Building.ipynb).")
    st.markdown("---")

    with st.spinner("Scoring test set..."):
        X_test, y_test, preds, probs = get_test_results(model, scalers, columns, df)

    roc_auc = roc_auc_score(y_test, probs)
    pr_auc  = average_precision_score(y_test, probs)
    report  = classification_report(y_test, preds, output_dict=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC",       f"{roc_auc:.4f}")
    c2.metric("PR-AUC",        f"{pr_auc:.4f}")
    c3.metric("Fraud Recall",  f"{report['1']['recall']*100:.1f}%")
    c4.metric("Fraud Precision",f"{report['1']['precision']*100:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"<h3 style='color:{WHITE};'>Confusion Matrix</h3>", unsafe_allow_html=True)
        cm = confusion_matrix(y_test, preds)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d",
                    cmap=sns.light_palette(ORANGE, as_cmap=True),
                    xticklabels=["Legitimate","Fraud"],
                    yticklabels=["Legitimate","Fraud"], ax=ax,
                    linewidths=0.5, linecolor=DARK_BG)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix", color=WHITE)
        fig.tight_layout(); st.pyplot(fig)

    with col2:
        st.markdown(f"<h3 style='color:{WHITE};'>ROC Curve</h3>", unsafe_allow_html=True)
        fpr, tpr, _ = roc_curve(y_test, probs)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, color=ORANGE, linewidth=2, label=f"AUC = {roc_auc:.4f}")
        ax.fill_between(fpr, tpr, alpha=0.08, color=ORANGE)
        ax.plot([0,1],[0,1], "--", color=GREY, linewidth=1, label="Random Guess")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve", color=WHITE)
        ax.legend(facecolor=CARD_BG, labelcolor=WHITE)
        fig.tight_layout(); st.pyplot(fig)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"<h3 style='color:{WHITE};'>Precision-Recall Curve</h3>", unsafe_allow_html=True)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(rec, prec, color=ORANGE, linewidth=2, label=f"PR-AUC = {pr_auc:.4f}")
        ax.fill_between(rec, prec, alpha=0.08, color=ORANGE)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve", color=WHITE)
        ax.legend(facecolor=CARD_BG, labelcolor=WHITE)
        fig.tight_layout(); st.pyplot(fig)

    with col2:
        st.markdown(f"<h3 style='color:{WHITE};'>Feature Importance</h3>", unsafe_allow_html=True)
        imp = pd.DataFrame({
            "feature":    columns,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=True).tail(15)

        fig, ax = plt.subplots(figsize=(5, 6))
        bars = ax.barh(imp["feature"], imp["importance"],
                       color=ORANGE, edgecolor="none")
        ax.set_title("Top 15 Feature Importances (XGBoost)", color=WHITE)
        ax.set_xlabel("Importance Score")
        fig.tight_layout(); st.pyplot(fig)

# ════════════════════════════════════════════════════════════════════
# PAGE 4 — LIVE PREDICTION
# ════════════════════════════════════════════════════════════════════
elif page == "Live Prediction":
    st.markdown(f"<h1 style='color:{ORANGE};'>⚡ Live Transaction Prediction</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:{LIGHT_GREY};'>Score any transaction using the trained XGBoost model in real time.</p>", unsafe_allow_html=True)
    st.markdown("---")

    pca_cols = [c for c in columns if c not in ("Amount_scaled", "Time_scaled")]
    mode     = st.radio("Input method", ["Sample from dataset", "Manual entry"], horizontal=True)

    if mode == "Sample from dataset":
        c1, c2 = st.columns([1, 2])
        with c1:
            sample_type = st.selectbox("Sample type", [
                "Random transaction",
                "Random known fraud",
                "Random known legitimate"
            ])
            draw = st.button("Draw Sample")

        if draw:
            if sample_type == "Random known fraud":
                sample = df[df["Class"] == 1].sample(1)
            elif sample_type == "Random known legitimate":
                sample = df[df["Class"] == 0].sample(1)
            else:
                sample = df.sample(1)
            st.session_state["sample"] = sample

        if "sample" in st.session_state:
            sample = st.session_state["sample"]
            st.dataframe(sample, use_container_width=True)

            row      = sample.iloc[0]
            inp      = pd.DataFrame([row[pca_cols].to_dict()])
            inp["Amount_scaled"] = scalers["amount_scaler"].transform(sample[["Amount"]])
            inp["Time_scaled"]   = scalers["time_scaler"].transform(sample[["Time"]])
            inp      = inp[columns]

            prob = model.predict_proba(inp)[0][1]
            pred = model.predict(inp)[0]

            st.markdown("---")
            actual = "Fraud" if row["Class"] == 1 else "Legitimate"
            st.markdown(f"<b style='color:{GREY};'>Actual label:</b> <span style='color:{WHITE};'>{actual}</span>", unsafe_allow_html=True)

            if pred == 1:
                st.markdown(f"""
<div style='background:#3D1500; border:1px solid {ORANGE}; border-left:5px solid {ORANGE};
border-radius:6px; padding:16px; margin-top:10px;'>
<span style='font-size:1.3rem;'>⚠️</span>
<span style='color:{ORANGE}; font-size:1.2rem; font-weight:700;'> FRAUD DETECTED</span><br>
<span style='color:{LIGHT_GREY};'>Fraud probability: <b style='color:{ORANGE};'>{prob*100:.2f}%</b></span>
</div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
<div style='background:#0D2E1A; border:1px solid #2ECC71; border-left:5px solid #2ECC71;
border-radius:6px; padding:16px; margin-top:10px;'>
<span style='font-size:1.3rem;'>✅</span>
<span style='color:#2ECC71; font-size:1.2rem; font-weight:700;'> LEGITIMATE TRANSACTION</span><br>
<span style='color:{LIGHT_GREY};'>Fraud probability: <b style='color:#2ECC71;'>{prob*100:.2f}%</b></span>
</div>""", unsafe_allow_html=True)

    else:
        c1, c2 = st.columns(2)
        with c1:
            time_val   = st.number_input("Time (seconds)", value=float(df["Time"].median()))
        with c2:
            amount_val = st.number_input("Amount ($)", value=float(df["Amount"].median()), min_value=0.0)

        st.markdown(f"<p style='color:{ORANGE}; font-weight:600; margin-top:12px;'>PCA Features V1 – V28</p>", unsafe_allow_html=True)
        v_vals = {}
        cols4  = st.columns(4)
        for i in range(1, 29):
            v_vals[f"V{i}"] = cols4[(i-1)%4].number_input(
                f"V{i}", value=float(df[f"V{i}"].median()), format="%.4f", key=f"v{i}"
            )

        if st.button("🔍 Predict Transaction", type="primary"):
            row = {**v_vals}
            row["Amount_scaled"] = scalers["amount_scaler"].transform([[amount_val]])[0][0]
            row["Time_scaled"]   = scalers["time_scaler"].transform([[time_val]])[0][0]
            inp = pd.DataFrame([row])[columns]

            prob = model.predict_proba(inp)[0][1]
            pred = model.predict(inp)[0]

            st.markdown("---")
            if pred == 1:
                st.markdown(f"""
<div style='background:#3D1500; border:1px solid {ORANGE}; border-left:5px solid {ORANGE};
border-radius:6px; padding:16px; margin-top:10px;'>
<span style='font-size:1.3rem;'>⚠️</span>
<span style='color:{ORANGE}; font-size:1.2rem; font-weight:700;'> FRAUD DETECTED</span><br>
<span style='color:{LIGHT_GREY};'>Fraud probability: <b style='color:{ORANGE};'>{prob*100:.2f}%</b></span>
</div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
<div style='background:#0D2E1A; border:1px solid #2ECC71; border-left:5px solid #2ECC71;
border-radius:6px; padding:16px; margin-top:10px;'>
<span style='font-size:1.3rem;'>✅</span>
<span style='color:#2ECC71; font-size:1.2rem; font-weight:700;'> LEGITIMATE TRANSACTION</span><br>
<span style='color:{LIGHT_GREY};'>Fraud probability: <b style='color:#2ECC71;'>{prob*100:.2f}%</b></span>
</div>""", unsafe_allow_html=True)
