import pandas as pd
import folium
from folium.plugins import MarkerCluster

def generate_full_map(csv_path, output_path):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Column mapping
    id_col = 'vessel_id'
    lat_col = 'latitude'
    lon_col = 'longitude'
    suspicious_col = 'illegal' 
    if 'is_suspicious' in df.columns:
        suspicious_col = 'is_suspicious'
    speed_col = 'speed_knots'
    class_col = 'vessel_class_name'

    # Center map
    m = folium.Map(location=[15.0, 90.0], zoom_start=5, tiles='CartoDB dark_matter')
    
    # Marker group for current positions
    marker_cluster = MarkerCluster(name="Current Vessel Locations").add_to(m)
    
    print("Processing 600 vessel paths...")
    
    vessels_processed = 0
    for vid, group in df.groupby(id_col):
        group = group.sort_values('timestamp')
        
        # Color coding
        is_suspicious = group[suspicious_col].any() # If any point was illegal
        color = '#ef4444' if is_suspicious else '#3b82f6' # Vibrant Red vs Blue
        
        # 1. Draw the FULL Path (Trajectory)
        path_points = group[[lat_col, lon_col]].dropna().values.tolist()
        if len(path_points) > 1:
            folium.PolyLine(
                path_points,
                color=color,
                weight=3,
                opacity=0.8,
                tooltip=f"Path: {vid} ({'SUSPICIOUS' if is_suspicious else 'NORMAL'})"
            ).add_to(m)
        
        # 2. Place a Marker only at the LATEST position
        latest = group.iloc[-1]
        lat, lon = latest[lat_col], latest[lon_col]
        if not pd.isna(lat) and not pd.isna(lon):
            folium.Marker(
                location=[lat, lon],
                icon=folium.Icon(color='red' if is_suspicious else 'blue', icon='ship', prefix='fa'),
                popup=f"<b>ID: {vid}</b><br>Type: {latest[class_col]}<br>Status: {'SUSPICIOUS' if is_suspicious else 'Normal'}"
            ).add_to(marker_cluster)
            
        vessels_processed += 1

    # Add a legend
    legend_html = '''
     <div style="position: fixed; 
     bottom: 50px; left: 50px; width: 160px; height: 90px; 
     background-color: rgba(255, 255, 255, 0.8); z-index:9999; font-size:14px;
     border-radius: 10px; padding: 10px; font-family: sans-serif;
     border: 1px solid grey;">
     <b>Risk Legend</b><br>
     &nbsp; <i class="fa fa-minus" style="color:#ef4444"></i> Suspicious Path<br>
     &nbsp; <i class="fa fa-minus" style="color:#3b82f6"></i> Normal Path
     </div>
     '''
    m.get_root().html.add_child(folium.Element(legend_html))

    m.save(output_path)
    print(f"Success! {vessels_processed} vessel paths mapped with color-coding.")

if __name__ == "__main__":
    try:
        generate_full_map('ais_bay_of_bengal_15k-1.csv', 'trajectory_map.html')
    except Exception as e:
        print(f"Error: {e}")
