import streamlit as st
import pandas as pd
import numpy as np
import pickle
import subprocess
from datetime import datetime

st.set_page_config(page_title="Behavioral Anomaly Detection", layout="wide")

# Custom styling
st.markdown("""
    <style>
    .main { padding: 20px; }
    h1 { color: #1f77b4; }
    </style>
""", unsafe_allow_html=True)

st.title("🔒 Behavioral Anomaly Detection System")
st.markdown("**Real-Time Detection of Intrusions & Compromised-Credential Activity**")

st.sidebar.header("⚙️ Configuration")

if st.sidebar.button("🚀 RUN DETECTION PIPELINE"):
    st.info("Starting pipeline...")
    
    # Step 1: Generate data
    with st.spinner("📊 Generating synthetic data..."):
        result = subprocess.run(["python", "data_gen.py"], capture_output=True, text=True)
        if result.returncode == 0:
            st.success("✅ Data generated")
        else:
            st.error(f"Error: {result.stderr}")
    
    # Step 2: Train model
    with st.spinner("🤖 Training model..."):
        result = subprocess.run(["python", "model_train.py"], capture_output=True, text=True)
        if result.returncode == 0:
            st.success("✅ Model trained")
            # Print training output
            with st.expander("Training Details"):
                st.code(result.stdout)
        else:
            st.error(f"Error: {result.stderr}")
    
    # Step 3: Load and display results
    try:
        df = pd.read_csv('synthetic_data.csv')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        with open('trained_model.pkl', 'rb') as f:
            saved = pickle.load(f)
            model = saved['model']
            features = saved['features']
            precision = saved['precision']
            recall = saved['recall']
            auc = saved['auc']
        
        # Feature engineering (same as training)
        entity_stats = df.groupby('entity_id').agg({
            'failed_auth_count': ['sum', 'mean'],
            'resource_accessed': 'nunique',
            'source_ip': 'nunique',
            'session_duration': ['mean', 'max'],
            'auth_method': lambda x: (x == 'password').sum()
        }).reset_index()
        
        entity_stats.columns = ['entity_id', 'total_failed_auth', 'avg_failed_auth', 
                                 'unique_resources', 'unique_ips', 'avg_session_dur', 
                                 'max_session_dur', 'password_attempts']
        
        df = df.merge(entity_stats, on='entity_id', how='left')
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['failed_auth_flag'] = (df['failed_auth_count'] > 0).astype(int)
        
        from sklearn.preprocessing import LabelEncoder
        le_auth = LabelEncoder()
        le_resource = LabelEncoder()
        df['auth_encoded'] = le_auth.fit_transform(df['auth_method'])
        df['resource_encoded'] = le_resource.fit_transform(df['resource_accessed'])
        
        X = df[features].fillna(0)
        
        # Predict
        predictions = model.predict(X)
        scores = model.score_samples(X)
        
        df['is_anomaly'] = (predictions == -1).astype(int)
        df['risk_score'] = 1 - (scores - scores.min()) / (scores.max() - scores.min())
        
        # RESULTS SECTION
        st.markdown("---")
        st.subheader(" DETECTION RESULTS")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Precision", f"{precision:.3f}")
        col2.metric("Recall", f"{recall:.3f}")
        col3.metric("AUC-ROC", f"{auc:.3f}")
        col4.metric("Total Sessions", len(df))
        
        st.markdown("---")
        st.subheader(" TOP FLAGGED ALERTS")
        st.markdown("*Highest risk anomalies detected*")
        
        top_anomalies = df[df['is_anomaly'] == 1].nlargest(20, 'risk_score')[[
            'entity_id', 'timestamp', 'resource_accessed', 'auth_method', 
            'source_ip', 'failed_auth_count', 'risk_score', 'label'
        ]].copy()
        
        if len(top_anomalies) > 0:
            st.dataframe(top_anomalies, use_container_width=True, height=400)
        else:
            st.info("No anomalies detected")
        
        st.markdown("---")
        st.subheader("📈 ANOMALY DISTRIBUTION BY ENTITY")
        
        anomaly_by_entity = df[df['is_anomaly'] == 1].groupby('entity_id').size().reset_index(name='count')
        anomaly_by_entity = anomaly_by_entity.sort_values('count', ascending=False).head(15)
        
        if len(anomaly_by_entity) > 0:
            st.dataframe(anomaly_by_entity, use_container_width=True)
        else:
            st.info("No anomalies to display")
        
        st.markdown("---")
        st.subheader(" SUMMARY")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Attack Patterns Detected:**")
            pattern_counts = df[df['is_anomaly'] == 1]['label'].value_counts()
            if len(pattern_counts) > 0:
                for pattern, count in pattern_counts.items():
                    st.write(f"- {pattern}: {count}")
            else:
                st.write("None")
        
        with col2:
            st.write("**Detection Stats:**")
            st.write(f"- Total Anomalies: {df['is_anomaly'].sum()}")
            st.write(f"- Detection Rate: {(df['is_anomaly'].sum() / len(df) * 100):.1f}%")
            st.write(f"- Avg Risk Score: {df[df['is_anomaly']==1]['risk_score'].mean():.2f}")
        
        st.success(" Detection pipeline completed successfully!")
        
    except Exception as e:
        st.error(f"Error loading results: {str(e)}")

st.markdown("---")
st.caption("HoneyWell Challenge | Behavioral Anomaly Detection")