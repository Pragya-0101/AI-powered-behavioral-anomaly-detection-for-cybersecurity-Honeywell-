import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

data = []

for i in range(2000):
    # Determine if normal or anomaly
    is_anomaly = random.random() < 0.05
    
    entity_id = f"user_{random.randint(1, 50)}"
    entity_type = random.choice(["user", "service_account", "edge_device"])
    timestamp = (datetime.now() - timedelta(days=random.randint(1, 30), 
                                             hours=random.randint(0, 23))).isoformat()
    
    if is_anomaly:
        # Anomaly patterns
        anomaly_type = random.choice(['brute_force', 'impossible_travel', 'credential_stuffing', 'lateral_movement'])
        
        if anomaly_type == 'brute_force':
            source_ip = f"203.0.113.{random.randint(1, 254)}"
            geo_location = f"{random.gauss(51.5, 1):.2f},{random.gauss(-0.1, 1):.2f}"
            resource_accessed = "api_gateway"
            auth_method = "password"
            session_duration = 10
            command_sequence = "[failed_login, failed_login, failed_login, failed_login, failed_login]"
            failed_count = random.randint(8, 15)
            
        elif anomaly_type == 'impossible_travel':
            source_ip = f"203.0.113.{random.randint(1, 254)}"
            geo_location = random.choice(["35.6,139.7", "51.5,-0.1", "-33.9,-18.4"])
            resource_accessed = random.choice(["file_server", "db_prod"])
            auth_method = "token"
            session_duration = 300
            command_sequence = "[login, access_resource, logout]"
            failed_count = 0
            
        elif anomaly_type == 'credential_stuffing':
            source_ip = f"203.0.113.50"
            geo_location = f"{random.gauss(51.5, 1):.2f},{random.gauss(-0.1, 1):.2f}"
            resource_accessed = "api_gateway"
            auth_method = "password"
            session_duration = 5
            command_sequence = "[failed_login, failed_login, failed_login]"
            failed_count = random.randint(5, 10)
            
        else:  # lateral_movement
            source_ip = f"192.168.1.{random.randint(1, 254)}"
            geo_location = f"{random.gauss(40.7, 1):.2f},{random.gauss(-74, 1):.2f}"
            resource_accessed = random.choice(["admin_panel", "backup_vault", "db_prod"])
            auth_method = "token"
            session_duration = 600
            command_sequence = "[login, access_admin, access_backup, logout]"
            failed_count = 0
        
        label = anomaly_type
    else:
        # Normal behavior
        source_ip = f"192.168.{random.randint(1, 254)}.{random.randint(1, 254)}"
        geo_location = f"{random.gauss(40.7, 2):.2f},{random.gauss(-74, 2):.2f}"
        resource_accessed = random.choice(["email", "file_server", "db_prod", "api_gateway"])
        auth_method = random.choice(["password", "token", "certificate"])
        session_duration = random.randint(60, 3600)
        command_sequence = "[login, access_resource, logout]"
        failed_count = random.randint(0, 1)
        label = "normal"
    
    device_fingerprint = f"OS/v{random.randint(1,3)}.{random.randint(0,9)},MAC/{random.randint(1000,9999)}"
    
    record = {
        'entity_id': entity_id,
        'entity_type': entity_type,
        'timestamp': timestamp,
        'source_ip': source_ip,
        'geo_location': geo_location,
        'resource_accessed': resource_accessed,
        'auth_method': auth_method,
        'session_duration': session_duration,
        'command_sequence': command_sequence,
        'device_fingerprint': device_fingerprint,
        'failed_auth_count': failed_count,
        'label': label
    }
    data.append(record)

df = pd.DataFrame(data)
df = df.sample(frac=1).reset_index(drop=True)
df.to_csv('synthetic_data.csv', index=False)
print(f" Generated {len(df)} records")
print(f"   Normal: {(df['label']=='normal').sum()}")
print(f"   Anomalies: {(df['label']!='normal').sum()}")

print(f"\n CSV Columns:")
print(df.columns.tolist())

print(f"\n First 5 rows:")
print(df.head())