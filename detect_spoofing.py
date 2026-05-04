import pandas as pd
import numpy as np
import json
import math

def detect_physics_anomalies(csv_path):
    df = pd.read_csv(csv_path)
    
    # AIS Sensor Spoofing Check (Hull Speed Logic)
    # Formula: Max Displacement Speed (Knots) = 1.34 * sqrt(Length in feet)
    # 1 Meter = 3.28084 Feet
    
    anomalies = []
    
    for idx, row in df.iterrows():
        length_m = row.get('vessel_length_m', 0)
        speed_knots = row.get('speed_knots', 0)
        
        if length_m > 0:
            length_ft = length_m * 3.28084
            theoretical_max_speed = 1.34 * math.sqrt(length_ft)
            
            # We allow a 50% margin for planing hulls or errors
            if speed_knots > theoretical_max_speed * 1.5:
                anomalies.append({
                    'mmsi': row.get('mmsi', 'Unknown'),
                    'speed': speed_knots,
                    'max_allowed': round(theoretical_max_speed * 1.5, 2),
                    'type': 'Sensor Spoofing'
                })
                
    return anomalies

# Process the data
csv_file = 'ais_bay_of_bengal_15k-1.csv'
try:
    results = detect_physics_anomalies(csv_file)
    print(f"Found {len(results)} physics-defying anomalies.")
    
    # Output to a json for the dashboard
    with open('spoofing_alerts.json', 'w') as f:
        json.dump(results, f)
except Exception as e:
    print(f"Error: {e}")
