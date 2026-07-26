# Behavioral Anomaly Detection for Cybersecurity

AI/ML system that learns normal user/device access behavior and flags anomalies 
(brute force, impossible travel, credential stuffing, lateral movement) in near 
real-time with an explainable risk score. 

## Quick Start
```bash
pip install streamlit pandas numpy scikit-learn
python data_gen.py
python model_train.py
streamlit run app.py
```

## Approach
- Synthetic access-log generator with injected attack patterns
- Feature engineering: per-entity behavioral stats (failed-auth rate, resource 
  diversity, session patterns)
- Isolation Forest for unsupervised anomaly detection
- Streamlit dashboard for risk-ranked alert visualization

## Results
Precision: 0.50 | Recall: 0.44 | AUC-ROC: 0.84 (on synthetic test data)

## Files
- `data_gen.py` — synthetic data generator
- `model_train.py` — feature engineering + Isolation Forest training
- `app.py` — Streamlit dashboard
- `notebooks/` — exploratory analysis and experimentation


Built for the HoneyWell Campus Challenge.