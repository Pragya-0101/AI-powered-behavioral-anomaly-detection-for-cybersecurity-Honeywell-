import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import pickle

print(" Reading synthetic_data.csv...")
df = pd.read_csv('synthetic_data.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
# Feature Engineering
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
# Session-level features
df['hour_of_day'] = df['timestamp'].dt.hour
df['failed_auth_flag'] = (df['failed_auth_count'] > 0).astype(int)
# Encode categorical
le_auth = LabelEncoder()
le_resource = LabelEncoder()
df['auth_encoded'] = le_auth.fit_transform(df['auth_method'])
df['resource_encoded'] = le_resource.fit_transform(df['resource_accessed'])
# Feature matrix
feature_cols = [
    'failed_auth_count', 'auth_encoded', 'resource_encoded',
    'session_duration', 'total_failed_auth', 'avg_failed_auth',
    'unique_resources', 'unique_ips', 'avg_session_dur', 'max_session_dur',
    'password_attempts', 'hour_of_day', 'failed_auth_flag'
]

X = df[feature_cols].fillna(0)
y = (df['label'] != 'normal').astype(int)
print(f" Data shape: {X.shape}")
print(f"   Anomalies: {y.sum()} / {len(y)}")
# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
# Train
print(" Training Isolation Forest...")
model = IsolationForest(contamination=0.05, random_state=42, n_estimators=100)
model.fit(X_train)
# Predict
y_pred_test = (model.predict(X_test) == -1).astype(int)
scores = model.score_samples(X_test)
# Metrics
precision = precision_score(y_test, y_pred_test, zero_division=0)
recall = recall_score(y_test, y_pred_test, zero_division=0)
auc = roc_auc_score(y_test, -scores)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_test).ravel()
# Results
print("\n" + "="*60)
print(" MODEL PERFORMANCE (Test Set)")
print("="*60)
print(f" Precision: {precision:.3f}")
print(f" Recall:    {recall:.3f}")
print(f" AUC-ROC:   {auc:.3f}")
print(f"\nConfusion Matrix:")
print(f"  True Negatives:  {tn}")
print(f"  False Positives: {fp}")
print(f"  False Negatives: {fn}")
print(f"  True Positives:  {tp}")
print(f"\nTotal Test Samples: {len(y_test)}")
print(f"Actual Anomalies: {y_test.sum()}")
print("="*60 + "\n")
# Save
print(" Saving model...")
with open('trained_model.pkl', 'wb') as f:
    pickle.dump({
        'model': model,
        'features': feature_cols,
        'precision': precision,
        'recall': recall,
        'auc': auc
    }, f)
print(" Model saved to trained_model.pkl")