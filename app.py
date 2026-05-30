"""
Credit Card Fraud Detection - Streamlit Dashboard
Interactive UI for fraud prediction and model analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score, precision_recall_curve

# ── Page Config ──
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}

.main-header h1 {
    color: #fff;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
}

.main-header p {
    color: #a0aec0;
    font-size: 1rem;
    margin: 0.5rem 0 0 0;
}

.metric-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

.metric-card h3 {
    color: #a0aec0;
    font-size: 0.85rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.5rem;
}

.metric-card .value {
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
}

.fraud-alert {
    background: linear-gradient(135deg, #e74c3c, #c0392b);
    color: white;
    padding: 1.5rem;
    border-radius: 12px;
    text-align: center;
    font-size: 1.3rem;
    font-weight: 600;
    box-shadow: 0 4px 15px rgba(231,76,60,0.4);
    animation: pulse 2s infinite;
}

.safe-alert {
    background: linear-gradient(135deg, #27ae60, #2ecc71);
    color: white;
    padding: 1.5rem;
    border-radius: 12px;
    text-align: center;
    font-size: 1.3rem;
    font-weight: 600;
    box-shadow: 0 4px 15px rgba(46,204,113,0.4);
}

@keyframes pulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.02); }
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #1a1a2e;
    border-radius: 8px;
    padding: 8px 20px;
    color: #a0aec0;
}

.stTabs [aria-selected="true"] {
    background-color: #302b63 !important;
    color: #fff !important;
}
</style>
""", unsafe_allow_html=True)

# ── Helper Functions ──
@st.cache_resource
def load_models():
    models = {}
    model_files = {
        'Logistic Regression': 'models/logistic_regression.pkl',
        'Random Forest': 'models/random_forest.pkl',
        'Isolation Forest': 'models/isolation_forest.pkl',
        'PCA Model': 'models/pca_model.pkl',
    }
    for name, path in model_files.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)
    if os.path.exists('models/feature_names.pkl'):
        models['feature_names'] = joblib.load('models/feature_names.pkl')
    return models

@st.cache_data
def load_data():
    df = pd.read_csv('creditcard.csv')
    return df

# ── Header ──
st.markdown("""
<div class="main-header">
    <h1>🛡️ Credit Card Fraud Detection</h1>
    <p>AI-Powered Real-Time Transaction Analysis • Logistic Regression • Random Forest • Isolation Forest • PCA</p>
</div>
""", unsafe_allow_html=True)

# ── Check Models ──
models = load_models()
if len(models) < 3:
    st.error("⚠️ Models not found! Please run `python train_models.py` first to train and save models.")
    st.stop()

# ── Sidebar ──
with st.sidebar:
    st.markdown("### 🎛️ Navigation")
    page = st.radio("Go to", ["🏠 Dashboard", "🔍 Predict Fraud", "📊 Model Comparison", "🧬 PCA Analysis", "📁 Dataset Explorer"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    This system uses **4 ML algorithms** to detect fraudulent credit card transactions:
    - **Logistic Regression** - Binary classification
    - **Random Forest** - Ensemble prediction
    - **Isolation Forest** - Anomaly detection
    - **PCA** - Dimensionality analysis
    """)
    st.markdown("---")
    st.markdown("**Dataset:** Kaggle Credit Card Fraud")
    st.markdown("**Transactions:** 284,807")
    st.markdown("**Fraud Rate:** 0.17%")

# ════════════════════════════════════════
# PAGE: Dashboard
# ════════════════════════════════════════
if page == "🏠 Dashboard":
    df = load_data()

    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <h3>Total Transactions</h3>
            <p class="value" style="color: #3498db;">{len(df):,}</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
            <h3>Fraud Cases</h3>
            <p class="value" style="color: #e74c3c;">{df['Class'].sum():,}</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <h3>Non-Fraud Cases</h3>
            <p class="value" style="color: #2ecc71;">{(df['Class']==0).sum():,}</p>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card">
            <h3>Fraud Rate</h3>
            <p class="value" style="color: #f39c12;">{df['Class'].mean()*100:.3f}%</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row
    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(
            values=df['Class'].value_counts().values,
            names=['Non-Fraud', 'Fraud'],
            color_discrete_sequence=['#2ecc71', '#e74c3c'],
            title='Transaction Distribution',
            hole=0.5
        )
        fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=df[df['Class']==0]['Amount'], name='Non-Fraud', marker_color='#2ecc71', opacity=0.7, nbinsx=50))
        fig.add_trace(go.Histogram(x=df[df['Class']==1]['Amount'], name='Fraud', marker_color='#e74c3c', opacity=0.7, nbinsx=50))
        fig.update_layout(title='Transaction Amount Distribution', barmode='overlay',
                          template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          xaxis_title='Amount ($)', yaxis_title='Count')
        st.plotly_chart(fig, use_container_width=True)

    # Time series
    fig = go.Figure()
    df_sample = df.sample(5000, random_state=42)
    fig.add_trace(go.Scatter(x=df_sample[df_sample['Class']==0]['Time'], y=df_sample[df_sample['Class']==0]['Amount'],
                             mode='markers', name='Non-Fraud', marker=dict(color='#2ecc71', size=3, opacity=0.5)))
    fig.add_trace(go.Scatter(x=df_sample[df_sample['Class']==1]['Time'], y=df_sample[df_sample['Class']==1]['Amount'],
                             mode='markers', name='Fraud', marker=dict(color='#e74c3c', size=8, opacity=0.9)))
    fig.update_layout(title='Transactions Over Time', template='plotly_dark',
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      xaxis_title='Time (seconds)', yaxis_title='Amount ($)')
    st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════
# PAGE: Predict Fraud
# ════════════════════════════════════════
elif page == "🔍 Predict Fraud":
    st.markdown("## 🔍 Real-Time Fraud Prediction")
    st.markdown("Enter transaction details or use a sample from the dataset.")

    feature_names = models.get('feature_names', [])

    tab1, tab2 = st.tabs(["📝 Manual Input", "🎲 Random Sample"])

    with tab1:
        st.markdown("#### Enter PCA-transformed feature values (V1-V28) and scaled Amount/Time:")
        cols = st.columns(4)
        input_vals = {}
        for i, feat in enumerate(feature_names):
            with cols[i % 4]:
                input_vals[feat] = st.number_input(feat, value=0.0, format="%.6f", key=f"manual_{feat}")

    with tab2:
        df = load_data()
        sample_type = st.radio("Sample type:", ["Random Non-Fraud", "Random Fraud", "Completely Random"])
        if st.button("🎲 Generate Random Sample", use_container_width=True):
            if sample_type == "Random Fraud":
                sample = df[df['Class'] == 1].sample(1, random_state=np.random.randint(10000))
            elif sample_type == "Random Non-Fraud":
                sample = df[df['Class'] == 0].sample(1, random_state=np.random.randint(10000))
            else:
                sample = df.sample(1, random_state=np.random.randint(10000))

            st.session_state['sample'] = sample
            st.session_state['actual_class'] = sample['Class'].values[0]

        if 'sample' in st.session_state:
            sample = st.session_state['sample']
            from sklearn.preprocessing import StandardScaler
            s_amount = StandardScaler()
            s_time = StandardScaler()
            s_amount.fit(df[['Amount']])
            s_time.fit(df[['Time']])

            sample_processed = sample.drop(['Class', 'Amount', 'Time'], axis=1).copy()
            sample_processed['Amount_scaled'] = s_amount.transform(sample[['Amount']])
            sample_processed['Time_scaled'] = s_time.transform(sample[['Time']])
            # Reorder to match feature_names
            sample_processed = sample_processed[feature_names]
            input_vals = sample_processed.iloc[0].to_dict()

            st.info(f"**Actual Label:** {'🔴 FRAUD' if st.session_state['actual_class'] == 1 else '🟢 NON-FRAUD'} | Amount: ${sample['Amount'].values[0]:.2f}")
            st.dataframe(sample_processed, use_container_width=True)

    st.markdown("---")
    model_choice = st.selectbox("Select Model for Prediction:", ["Logistic Regression", "Random Forest", "Isolation Forest", "All Models"])

    if st.button("🚀 Predict", type="primary", use_container_width=True):
        input_df = pd.DataFrame([input_vals])[feature_names]

        if model_choice == "All Models" :
            cols = st.columns(3)
            for i, (name, key) in enumerate([("Logistic Regression", "Logistic Regression"),
                                              ("Random Forest", "Random Forest"),
                                              ("Isolation Forest", "Isolation Forest")]):
                model = models[key]
                if key == "Isolation Forest":
                    pred = model.predict(input_df)
                    result = 1 if pred[0] == -1 else 0
                    confidence = abs(model.score_samples(input_df)[0])
                else:
                    pred = model.predict(input_df)
                    result = pred[0]
                    confidence = model.predict_proba(input_df)[0][1]

                with cols[i]:
                    if result == 1:
                        st.markdown(f'<div class="fraud-alert">🚨 {name}<br>FRAUD DETECTED<br>Confidence: {confidence:.4f}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="safe-alert">✅ {name}<br>LEGITIMATE<br>Confidence: {1-confidence:.4f}</div>', unsafe_allow_html=True)
        else:
            model = models[model_choice]
            if model_choice == "Isolation Forest":
                pred = model.predict(input_df)
                result = 1 if pred[0] == -1 else 0
                score = abs(model.score_samples(input_df)[0])
                conf_text = f"Anomaly Score: {score:.4f}"
            else:
                pred = model.predict(input_df)
                result = pred[0]
                proba = model.predict_proba(input_df)[0]
                conf_text = f"Fraud Probability: {proba[1]*100:.2f}%"

            if result == 1:
                st.markdown(f'<div class="fraud-alert">🚨 FRAUD DETECTED<br>{conf_text}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="safe-alert">✅ LEGITIMATE TRANSACTION<br>{conf_text}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════
# PAGE: Model Comparison
# ════════════════════════════════════════
elif page == "📊 Model Comparison":
    st.markdown("## 📊 Model Performance Comparison")

    if os.path.exists('models/model_comparison.csv'):
        results_df = pd.read_csv('models/model_comparison.csv')

        # Metrics cards
        for _, row in results_df.iterrows():
            st.markdown(f"### {row['Model']}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Precision", f"{row['Precision']:.4f}")
            c2.metric("Recall", f"{row['Recall']:.4f}")
            c3.metric("F1-Score", f"{row['F1-Score']:.4f}")
            st.markdown("---")

        # Bar chart
        fig = go.Figure()
        for metric in ['Precision', 'Recall', 'F1-Score']:
            fig.add_trace(go.Bar(name=metric, x=results_df['Model'], y=results_df[metric]))
        fig.update_layout(barmode='group', title='Model Comparison - Fraud Detection Metrics',
                          template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          yaxis_title='Score', yaxis_range=[0, 1.05])
        st.plotly_chart(fig, use_container_width=True)

        # Show saved plots
        col1, col2 = st.columns(2)
        if os.path.exists('plots/roc_comparison.png'):
            with col1:
                st.image('plots/roc_comparison.png', caption='ROC Curve Comparison')
        if os.path.exists('plots/precision_recall_comparison.png'):
            with col2:
                st.image('plots/precision_recall_comparison.png', caption='Precision-Recall Curve')

        col1, col2, col3 = st.columns(3)
        if os.path.exists('plots/lr_confusion_matrix.png'):
            with col1:
                st.image('plots/lr_confusion_matrix.png', caption='Logistic Regression')
        if os.path.exists('plots/rf_confusion_matrix.png'):
            with col2:
                st.image('plots/rf_confusion_matrix.png', caption='Random Forest')
        if os.path.exists('plots/iso_confusion_matrix.png'):
            with col3:
                st.image('plots/iso_confusion_matrix.png', caption='Isolation Forest')

        if os.path.exists('plots/rf_feature_importance.png'):
            st.image('plots/rf_feature_importance.png', caption='Random Forest - Feature Importance')
    else:
        st.warning("Run `python train_models.py` first to generate comparison data.")

# ════════════════════════════════════════
# PAGE: PCA Analysis
# ════════════════════════════════════════
elif page == "🧬 PCA Analysis":
    st.markdown("## 🧬 PCA Analysis")
    st.info("**Note:** Features V1-V28 in this dataset are already the result of PCA transformation applied to the original confidential features.")

    if 'PCA Model' in models:
        pca = models['PCA Model']
        explained = pca.explained_variance_ratio_
        cumulative = np.cumsum(explained)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Components", len(explained))
        n95 = int(np.argmax(cumulative >= 0.95) + 1)
        col2.metric("Components for 95%", n95)
        col3.metric("Top 5 Variance", f"{cumulative[4]*100:.1f}%")

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(x=list(range(1, len(explained)+1)), y=explained,
                         labels={'x': 'Component', 'y': 'Variance Ratio'},
                         title='Individual Explained Variance', color_discrete_sequence=['#3498db'])
            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=list(range(1, len(cumulative)+1)), y=cumulative,
                                     mode='lines+markers', marker=dict(size=4), line=dict(color='#e74c3c')))
            fig.add_hline(y=0.95, line_dash="dash", line_color="white", annotation_text="95% threshold")
            fig.update_layout(title='Cumulative Explained Variance', template='plotly_dark',
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                              xaxis_title='Components', yaxis_title='Cumulative Variance')
            st.plotly_chart(fig, use_container_width=True)

        if os.path.exists('plots/pca_2d_scatter.png'):
            st.image('plots/pca_2d_scatter.png', caption='PCA 2D Projection - Fraud vs Non-Fraud')
    else:
        st.warning("PCA model not found. Run training first.")

# ════════════════════════════════════════
# PAGE: Dataset Explorer
# ════════════════════════════════════════
elif page == "📁 Dataset Explorer":
    st.markdown("## 📁 Dataset Explorer")
    df = load_data()

    tab1, tab2, tab3 = st.tabs(["📋 Data Preview", "📈 Statistics", "🔎 Feature Analysis"])

    with tab1:
        filter_class = st.selectbox("Filter by class:", ["All", "Non-Fraud (0)", "Fraud (1)"])
        if filter_class == "Fraud (1)":
            display_df = df[df['Class'] == 1]
        elif filter_class == "Non-Fraud (0)":
            display_df = df[df['Class'] == 0]
        else:
            display_df = df
        st.dataframe(display_df.head(100), use_container_width=True)
        st.caption(f"Showing first 100 of {len(display_df):,} rows")

    with tab2:
        st.dataframe(df.describe(), use_container_width=True)

    with tab3:
        feature = st.selectbox("Select feature:", df.columns.tolist())
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df, x=feature, color='Class', barmode='overlay',
                               color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
                               title=f'{feature} Distribution by Class')
            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.box(df, x='Class', y=feature, color='Class',
                         color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
                         title=f'{feature} Box Plot by Class')
            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#666; padding:1rem;">
    <p>🛡️ Credit Card Fraud Detection System | Built with Streamlit & Scikit-learn</p>
    <p style="font-size:0.8rem;">Algorithms: Logistic Regression • Random Forest • Isolation Forest • PCA Analysis</p>
</div>
""", unsafe_allow_html=True)
