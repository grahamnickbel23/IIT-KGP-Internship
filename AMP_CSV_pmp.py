import os
import requests
import pandas as pd
import numpy as np

print("--- Step 1: Fetching Basin-Scale Historical Rainfall Data ---")

# 1. Define geographic boundaries matching your Guadalupe DEM exactly
lon_min, lon_max = -99.6, -97.0
lat_min, lat_max = 28.6, 30.2

# Create a 4x4 coordinate grid across the basin for an efficient, lightweight test run
lon_points = np.linspace(lon_min, lon_max, 4)
lat_points = np.linspace(lat_min, lat_max, 4)

# Define our historical timeline (30 years)
start_year = 1996
end_year = 2025

amp_records = []
station_idx = 1

print(f"Generating data points across Guadalupe grid matrix...")

# 2. Loop through each grid coordinate intersection
for lon in lon_points:
    for lat in lat_points:
        lon_round = round(float(lon), 4)
        lat_round = round(float(lat), 4)
        station_id = f"STATION_{station_idx:02d}"
        
        print(f" Fetching weather history for {station_id} at (Lon: {lon_round}, Lat: {lat_round})...")
        
        # Build request URL targeting NASA POWER Daily Precipitation parameters (PRECTOTCORR)
        url = (
            f"https://power.larc.nasa.gov/api/temporal/daily/point?"
            f"parameters=PRECTOTCORR&community=AG&longitude={lon_round}&latitude={lat_round}&"
            f"start={start_year}0101&end={end_year}1231&format=JSON"
        )
        
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                data = response.json()
                # Extract the daily time-series dictionary
                daily_records = data['properties']['parameter']['PRECTOTCORR']
                
                # Convert the dictionary into a manageable Pandas DataFrame
                df_daily = pd.DataFrame(list(daily_records.items()), columns=['Date_Str', 'Precip_mm'])
                
                # Extract the Year from the date string key (Format: YYYYMMDD)
                df_daily['Year'] = df_daily['Date_Str'].str[:4].astype(int)
                
                # Filter out any missing/invalid telemetry flags (-999)
                df_daily = df_daily[df_daily['Precip_mm'] >= 0]
                
                # Hydrological extraction: Isolate the single absolute maximum rain depth for each year
                annual_max = df_daily.groupby('Year')['Precip_mm'].max().reset_index()
                
                # Save records for our collection profile
                for _, row in annual_max.iterrows():
                    amp_records.append({
                        'Station_ID': station_id,
                        'Longitude': lon_round,
                        'Latitude': lat_round,
                        'Year': int(row['Year']),
                        'AMP_mm': row['Precip_mm']
                    })
            else:
                print(f"   Warning: Could not connect to data cell for station {station_id}.")
        except Exception as e:
            print(f"   Connection error encountered at station {station_id}: {e}")
            
        station_idx += 1

# 3. Compile and export compiled dataset to workspace
if amp_records:
    df_amp = pd.DataFrame(amp_records)
    output_csv = "Guadalupe_Regional_AMP.csv"
    df_amp.to_csv(output_csv, index=False)
    print("\n--- Step 1 Complete ---")
    print(f"Success! Historical Annual Maximum Precipitation file saved as: '{output_csv}'")
    print(df_amp.head(15))
else:
    print("\nError: No weather records could be retrieved. Please check your internet connection.")