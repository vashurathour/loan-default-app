import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Default Predictor",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Loan Default Predictor")
st.markdown("Predict whether a customer is likely to **default** on their loan.")

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model    = joblib.load("model_rf.pkl")
    scaler   = joblib.load("scaler.pkl")
    features = joblib.load("features.pkl")
    return model, scaler, features

@st.cache_data
def load_data():
    return pd.read_csv("Loan_Data.csv")

try:
    model, scaler, FEATURES = load_model()
    model_loaded = True
except:
    model_loaded = False
    st.warning("⚠️ Model not found. Run all notebook cells first, then reload this app.")

df = load_data()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Data Explorer", "📈 Model Insights"])


# ════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Enter Customer Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        income = st.number_input("Annual Income ($)", 1000, 200000, 70000, step=1000)
        fico_score = st.slider("FICO Score", 400, 850, 650)
        years_employed = st.slider("Years Employed", 0, 10, 4)

    with col2:
        loan_amt = st.number_input("Loan Amount ($)", 100, 15000, 4000, step=100)
        total_debt = st.number_input("Total Debt Outstanding ($)", 0, 50000, 8000, step=500)
        credit_lines = st.slider("Credit Lines Outstanding", 0, 5, 1)

    with col3:
        st.markdown("#### 📋 Input Summary")
        st.write(f"- **Income:** ${income:,}")
        st.write(f"- **FICO:** {fico_score}")
        st.write(f"- **Loan:** ${loan_amt:,}")
        st.write(f"- **Total Debt:** ${total_debt:,}")
        st.write(f"- **Employed:** {years_employed} yrs")
        st.write(f"- **Credit Lines:** {credit_lines}")

    st.markdown("---")

    if st.button("🔮 Predict Default Risk", use_container_width=True, type="primary"):
        if model_loaded:
            # Feature engineering (same as notebook)
            debt_to_income = total_debt / (income + 1)
            loan_to_income = loan_amt  / (income + 1)
            fico_band = pd.cut([fico_score], bins=[0,580,620,660,700,850],
                               labels=[0,1,2,3,4])[0]

            input_df = pd.DataFrame([{
                'credit_lines_outstanding': credit_lines,
                'loan_amt_outstanding':     loan_amt,
                'total_debt_outstanding':   total_debt,
                'income':                   income,
                'years_employed':           years_employed,
                'fico_score':               fico_score,
                'debt_to_income':           debt_to_income,
                'loan_to_income':           loan_to_income,
                'fico_band':                int(fico_band)
            }])

            prob = model.predict_proba(input_df[FEATURES])[0][1]
            pred = int(prob >= 0.5)

            # Result display
            col_res1, col_res2 = st.columns([1, 2])

            with col_res1:
                if pred == 1:
                    st.error(f"### ⚠️ HIGH RISK\nDefault Probability: **{prob*100:.1f}%**")
                else:
                    st.success(f"### ✅ LOW RISK\nDefault Probability: **{prob*100:.1f}%**")

            with col_res2:
                # Gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    title={'text': "Default Probability (%)"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "tomato" if pred == 1 else "steelblue"},
                        'steps': [
                            {'range': [0,  40], 'color': '#d4edda'},
                            {'range': [40, 65], 'color': '#fff3cd'},
                            {'range': [65,100], 'color': '#f8d7da'},
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 3},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig.update_layout(height=250, margin=dict(t=30, b=10))
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("Model not loaded. Run the notebook first.")


# ════════════════════════════════════════════════════════════════════════
# TAB 2 — DATA EXPLORER
# ════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Default Rate", f"{df['default'].mean()*100:.1f}%")
    col3.metric("Avg Income", f"${df['income'].mean():,.0f}")
    col4.metric("Avg FICO", f"{df['fico_score'].mean():.0f}")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        # Default distribution
        default_counts = df['default'].value_counts().reset_index()
        default_counts.columns = ['Default', 'Count']
        default_counts['Default'] = default_counts['Default'].map({0: 'No Default', 1: 'Default'})
        fig1 = px.pie(default_counts, values='Count', names='Default',
                      title='Default Distribution',
                      color_discrete_map={'No Default': 'steelblue', 'Default': 'tomato'})
        st.plotly_chart(fig1, use_container_width=True)

    with col_right:
        # Feature vs default
        feat_select = st.selectbox("Select feature to explore:", 
                                   ['income', 'fico_score', 'loan_amt_outstanding',
                                    'total_debt_outstanding', 'years_employed'])
        fig2 = px.histogram(df, x=feat_select, color='default',
                            barmode='overlay', opacity=0.7,
                            color_discrete_map={0: 'steelblue', 1: 'tomato'},
                            labels={'default': 'Default'},
                            title=f'{feat_select} by Default Status')
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Raw Data")
    st.dataframe(df.head(100), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL INSIGHTS
# ════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        try:
            st.image("model_evaluation.png", caption="ROC Curve & Confusion Matrix", use_column_width=True)
        except:
            st.info("Run notebook Cell 8 to generate this chart.")

    with col2:
        try:
            st.image("feature_importance.png", caption="Feature Importance", use_column_width=True)
        except:
            st.info("Run notebook Cell 9 to generate this chart.")

    st.markdown("---")
    st.subheader("FICO Score vs Default Rate")

    fico_bins = pd.cut(df['fico_score'], bins=[400,550,600,650,700,750,850],
                       labels=['400-550','550-600','600-650','650-700','700-750','750-850'])
    fico_default = df.groupby(fico_bins)['default'].mean().reset_index()
    fico_default.columns = ['FICO Band', 'Default Rate']
    fico_default['Default Rate %'] = (fico_default['Default Rate'] * 100).round(1)

    fig3 = px.bar(fico_default, x='FICO Band', y='Default Rate %',
                  color='Default Rate %',
                  color_continuous_scale=['green','yellow','red'],
                  title='Default Rate by FICO Score Band',
                  text='Default Rate %')
    fig3.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    st.plotly_chart(fig3, use_container_width=True)
