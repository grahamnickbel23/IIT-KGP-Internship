import os
import numpy as np
import pandas as pd
import warnings
# CRITICAL IMPORT FIX:
import dataretrieval.nwis as nwis

# Turn off the deprecation warning to keep your terminal clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

print("Connecting to official USGS servers... Downloading 100 years of data...")

# 1. Target parameters for Guadalupe River at Victoria, TX
site_id = '08176500' 
parameter_code = '00060' # Shorthand for Streamflow/Discharge

# 2. Set the 100-year time window (1926 to 2026)
start_date = '1926-01-01'
end_date = '2026-01-01'

# 3. Fetch the data securely from the USGS server
df, metadata = nwis.get_dv(sites=site_id, parameterCd=parameter_code, start=start_date, end=end_date)

# 4. Reset the index so the date column becomes a normal column
df = df.reset_index()

# 5. Automatically find the water measurement column
flow_column = [col for col in df.columns if '00060' in col and not col.endswith('_cd')][0]

# 6. Extract just the Date and the numeric Flow values
df = df[['datetime', flow_column]]

# 7. Rename columns cleanly
df.columns = ['Date', 'Discharge_CFS']

# 8. Save it directly as a clean 100-Year CSV file
output_file = 'Guadalupe_River_100_Years.csv'
df.to_csv(output_file, index=False)

print(f"\nFinished successfully! Saved {len(df)} daily records.")
print(f"Check your VS Code folder for the file: '{output_file}'")