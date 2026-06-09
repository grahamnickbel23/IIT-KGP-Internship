import os
import warnings
import dataretrieval.nwis as nwis
import pandas as pd

# 1. Turn off deprecation warnings to keep the terminal output pristine and clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 2. Define directory paths
BASE_DIR = r"C:\Users\Saikat Mohis\Desktop\IIT_KGP_CODE"
OUTPUT_DIR = os.path.join(BASE_DIR, "hydrograph")

# Create the 'hydrograph' folder if it doesn't exist yet
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"--> Created target folder structure at: '{OUTPUT_DIR}'\n")
else:
    print(f"--> Target folder found: '{OUTPUT_DIR}'. Files will be saved here.\n")

# 3. Master Dictionary mapping the 11 Station IDs to their exact requested file names
stations = {
    "08165500": "Guadalupe River at Hunt",
    "08166200": "Guadalupe River at Kerrville",
    "08167000": "Guadalupe River at Comfort",
    "08167200": "Guadalupe River near Bergheim",
    "08167500": "Guadalupe River near Spring Branch",
    "08167800": "Guadalupe River at Sattler",
    "08168500": "Guadalupe River above Comal River at New Braunfels",
    "08173900": "Guadalupe River at Gonzales",
    "08175800": "Guadalupe River at Cuero",
    "08176500": "Guadalupe River at Victoria",
    "08188810": "Guadalupe River at SH 35 near Tivoli"
}

# 4. Set global time-series parameters (50 Years: 1976 to 2026)
START_DATE = "1976-01-01"
END_DATE = "2026-01-01"
PARAMETER_CODE = "00060"  # Mean Daily Streamflow/Discharge in CFS

print("==================================================================")
# The user's target timeframe is set from 1976 to 2026.
print("    STARTING BATCH DOWNLOAD ENGINE FOR 11 GUADALUPE STATIONS      ")
print("==================================================================\n")

# 5. Core Execution Loop
for index, (station_id, station_name) in enumerate(stations.items(), start=1):
    # Construct your specific requested naming style: ID_Name.csv
    file_name = f"{station_id}_{station_name}.csv"
    save_path = os.path.join(OUTPUT_DIR, file_name)
    
    print(f"[{index}/11] Contacting USGS for Station {station_id} ({station_name})...")
    
    try:
        # Fetch data securely via the official dataretrieval pipe API
        df, metadata = nwis.get_dv(sites=station_id, parameterCd=PARAMETER_CODE, start=START_DATE, end=END_DATE)
        
        if df.empty:
            print(f"      ⚠️ WARNING: Station {station_id} returned an empty record for this period. Skipping.")
            continue
            
        # Clean up data structures internally
        df = df.reset_index()
        
        # Dynamically identify the flow measurements column name
        flow_column = [col for col in df.columns if '00060' in col and not col.endswith('_cd')][0]
        
        # Isolate exactly what we need
        df = df[['datetime', flow_column]]
        df.columns = ['Date', 'Discharge_CFS']
        
        # Force correct data type and format string
        df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
        
        # Save explicitly as a clean CSV without tracking indices
        df.to_csv(save_path, index=False)
        print(f"      ✅ SUCCESS: Saved {len(df)} records to lines -> '{file_name}'")
        
    except Exception as e:
        # Prevents one bad server link from crashing your entire 11-station process
        print(f"      ❌ ERROR: Could not process station {station_id}. Reason: {e}")

print("\n==================================================================")
print("    ALL DOWNLOADS COMPLETE! CHECK YOUR 'hydrograph' FOLDER       ")
print("==================================================================")