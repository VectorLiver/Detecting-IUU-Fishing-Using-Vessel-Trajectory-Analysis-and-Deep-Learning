import pandas as pd
import json

def process_advanced_analytics(csv_path):
    df = pd.read_csv(csv_path)
    
    # 1. Seasonality Analysis
    season_stats = df.groupby('monsoon_season')['illegal'].mean().to_dict()
    
    # 2. MPA Incursion Analysis
    mpa_violations = df[df['in_mpa'] == 1]['vessel_class_name'].value_counts().head(5).to_dict()
    
    # 3. Dark Vessel Gap Analysis (SAR vs AIS)
    # High Risk: SAR Detected (1) but AIS Disabled (1)
    dark_gap = len(df[(df['sar_detected'] == 1) & (df['ais_disabled'] == 1)])
    total_sar = len(df[df['sar_detected'] == 1])
    
    # 4. Behavioral Archetype Profiling (Radar Data)
    archetypes = df.groupby('vessel_class_name').agg({
        'speed_knots': 'mean',
        'turning_rate_deg_min': 'mean',
        'loitering_time_hours': 'mean',
        'distance_from_shore_km': 'mean'
    }).head(3).to_dict('index')
    
    # 5. Coopering (Transshipment)
    rendezvous_count = len(df[df['vessel_rendezvous'] == 1])
    offload_count = len(df[df['catch_offload_detected'] == 1])
    
    # 6. Journey Signature (Mean Distance at Sea)
    mean_sea_dist = df['distance_from_shore_km'].mean()

    analytics = {
        "seasonality": season_stats,
        "mpa_violations": mpa_violations,
        "dark_vessel_gap": {
            "gaps": dark_gap,
            "total_sar": total_sar,
            "percentage": round((dark_gap / total_sar * 100), 2) if total_sar > 0 else 0
        },
        "archetypes": archetypes,
        "coopering": {
            "rendezvous": rendezvous_count,
            "offloads": offload_count
        },
        "journey": {
            "mean_dist": round(mean_sea_dist, 2)
        }
    }
    
    return analytics

csv_file = 'ais_bay_of_bengal_15k-1.csv'
try:
    results = process_advanced_analytics(csv_file)
    with open('advanced_analytics.json', 'w') as f:
        json.dump(results, f)
    print("Advanced Research Analytics Generated Successfully.")
except Exception as e:
    print(f"Error: {e}")
