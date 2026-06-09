import os
import requests
import pandas as pd

print("--- Downloading Target Station Rainfall History ---")

# 1. Map the 11 specific river stations to their physical coordinates
stations = {
    "08165500": {"name": "Guadalupe River at Hunt", "lat": 30.0116, "lon": -99.3323},
    "08166200": {"name": "Guadalupe River at Kerrville", "lat": 30.0435, "lon": -99.1462},
    "08167000": {"name": "Guadalupe River at Comfort", "lat": 29.9724, "lon": -98.9042},
    "08167200": {"name": "Guadalupe River near Bergheim", "lat": 29.8594, "lon": -98.6656},
    "08167500": {"name": "Guadalupe River near Spring Branch", "lat": 29.8355, "lon": -98.3833},
    "08167800": {"name": "Guadalupe River at Sattler", "lat": 29.8655, "lon": -98.1758},
    "08168500": {"name": "Guadalupe River above Comal River at New Braunfels", "lat": 29.7077, "lon": -98.1186},
    "08173900": {"name": "Guadalupe River at Gonzales", "lat": 29.4969, "lon": -97.4528},
    "08175800": {"name": "Guadalupe River at Cuero", "lat": 29.1014, "lon": -97.3211},
    "08176500": {"name": "Guadalupe River at Victoria", "lat": 28.7983, "lon": -97.0147},
    "08188810": {"name": "Guadalupe River at SH 35 near Tivoli", "lat": 28.5039, "lon": -96.8406}
}

# 2. Automatically build the clean output subdirectory
output_folder = "rainfall"
os.makedirs(output_folder, exist_ok=True)
print(f"Created/Verified directory path: '{output_folder}/'\n")

# Setup download time configuration window (30 years)
start_date = "19960101"
end_date = "20251231"

# 3. Process each targeted location sequentially
for station_id, info in stations.items():
    print(f"Downloading telemetry for {station_id} ({info['name']})...")
    
    # Build URL string hitting NASA's point-data archive
    url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point?"
        f"parameters=PRECTOTCORR&community=AG&longitude={info['lon']}&latitude={info['lat']}&"
        f"start={start_date}&end={end_date}&format=JSON"
    )
    
    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            data = response.json()
            daily_series = data['properties']['parameter']['PRECTOTCORR']
            
            # Map structural raw JSON to data arrays
            df = pd.DataFrame(list(daily_series.items()), columns=['Date_Raw', 'Daily_Precip_mm'])
            
            # Clean anomalous missing flags (-999) if they appear
            df = df[df['Daily_Precip_mm'] >= 0]
            
            # Formulate year features for easy tracking later
            df['Year'] = df['Date_Raw'].str[:4].astype(int)
            
            # Construct the teacher's exact file layout naming specification
            filename = f"{station_id}_rainfall_{info['name']}.csv"
            file_path = os.path.join(output_folder, filename)
            
            # Save the clean station tracking sheet
            df.to_csv(file_path, index=False)
            print(f"   --> Successfully saved: {file_path}")
        else:
            print(f"   Warning: Server returned error code {response.status_code} for station {station_id}")
            
    except Exception as e:
        print(f"   Critical download interruption at station {station_id}: {e}")

print("\n--- Process Finished! Check your new 'rainfall' folder for results. ---")