import os
import pandas as pd
import numpy as np

print("--- Step 2: Running Hershfield Statistical Method ---")

input_csv = "Guadalupe_Regional_AMP.csv"
output_csv = "Guadalupe_Station_PMP.csv"

if not os.path.exists(input_csv):
    print(f"Error: Missing '{input_csv}'. Please run Step 1 first.")
else:
    # Load our annual maximum precipitation records
    df = pd.read_csv(input_csv)
    station_stats = []

    # Process each station one by one
    for station_id, group in df.groupby('Station_ID'):
        lon = group['Longitude'].iloc[0]
        lat = group['Latitude'].iloc[0]
        amp_values = group['AMP_mm'].values
        n = len(amp_values)
        
        # 1. Calculate complete 30-year series metrics
        mean_n = np.mean(amp_values)
        std_n = np.std(amp_values, ddof=1) # ddof=1 uses sample standard deviation
        
        # 2. Find and omit the absolute maximum storm outlier
        X_M = np.max(amp_values)
        
        # Safely remove exactly one instance of the maximum value
        idx_to_drop = np.argmax(amp_values)
        reduced_amp = np.delete(amp_values, idx_to_drop)
        
        # 3. Calculate metrics for the reduced series (n-1)
        mean_n_1 = np.mean(reduced_amp)
        std_n_1 = np.std(reduced_amp, ddof=1)
        
        # 4. Compute the individual station frequency factor (km)
        km = (X_M - mean_n_1) / std_n_1 if std_n_1 > 0 else 0
        
        station_stats.append({
            'Station_ID': station_id,
            'Longitude': lon,
            'Latitude': lat,
            'mean_n': mean_n,
            'std_n': std_n,
            'km': km
        })

    # Convert calculations into a DataFrame
    df_stats = pd.DataFrame(station_stats)
    
    # 5. Extract the regional envelope peak frequency factor (km_max)
    km_max = df_stats['km'].max()
    print(f"Regional Envelope Peak Frequency Factor (k_m_max): {km_max:.4f}")
    
    # 6. Apply the final regional equation to compute point PMP depths
    df_stats['PMP_mm'] = df_stats['mean_n'] + (km_max * df_stats['std_n'])
    
    # Save the clean coordinates and their computed PMP depths to a new CSV
    df_output = df_stats[['Station_ID', 'Longitude', 'Latitude', 'PMP_mm']]
    df_output.to_csv(output_csv, index=False)
    
    print("\n--- Step 2 Complete ---")
    print(f"Success! Calculated point PMP values saved as: '{output_csv}'")
    print("\nPreview of Station PMP Values (mm):")
    print(df_output.head(10))