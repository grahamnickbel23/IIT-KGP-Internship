import dataretrieval.nwis as nwis
import pandas as pd
import warnings

# 1. Turn off the deprecation warning to keep your terminal clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

print("Connecting to official USGS servers... Downloading 50 years of data...")

# 2. Target parameters for Guadalupe River at Victoria, TX
site_id = '08176500' 
parameter_code = '00060' # Shorthand for Streamflow/Discharge

# 3. Set the 50-year time window (1976 to 2026)
start_date = '1976-01-01'
end_date = '2026-01-01'

# 4. Fetch the data securely
df, metadata = nwis.get_dv(sites=site_id, parameterCd=parameter_code, start=start_date, end=end_date)

# 5. Reset the index so the date column becomes a normal column
df = df.reset_index()

# 6. Automatically find the exact water measurement column 
# (Bypasses any sudden naming changes by the USGS database)
flow_column = [col for col in df.columns if '00060' in col and not col.endswith('_cd')][0]

# 7. Extract just the Date and the numeric Flow values
df = df[['datetime', flow_column]]

# 8. Rename them to look professional
df.columns = ['Date', 'Discharge_CFS']

# 9. Save it directly as a clean CSV file
output_file = 'Guadalupe_River_50_Years.csv'
df.to_csv(output_file, index=False)

print(f"\nFinished successfully! Saved {len(df)} daily records.")
print(f"Check your VS Code folder for the file: '{output_file}'")