import os
import numpy as np
import pandas as pd
import rasterio
from whitebox import WhiteboxTools

# Initialize WhiteboxTools
wbt = WhiteboxTools()
wbt.set_verbose_mode(True)

# Maximize CPU core threading performance
wbt.set_max_procs(-1) 

# 1. DEFINE PATHS
dem_metric = "Guadalupe_Projected_DEM.tif"
csv_hydro = "Guadalupe_River_50_Years.csv"

# Intermediate outputs
dem_filled = "Guadalupe_Filled_DEM.tif"
fdr = "Guadalupe_Flow_Direction.tif"
fac = "Guadalupe_Flow_Accumulation.tif"
streams = "Guadalupe_Streams.tif"
hand = "Guadalupe_HAND.tif"
output_flood_map = "Guadalupe_Flood_Depth_50Y.tif"

print("=============================================")
print("STARTING FAST GUADALUPE FLOOD MAPPING ENGINE")
print("=============================================\n")

# ----------------------------------------------------
# STEP 1: HIGH-SPEED TERRAIN CLEANING (FILLING)
# ----------------------------------------------------
print("Step 1: Running High-Speed Depression Filling...")
wbt.fill_depressions(dem=dem_metric, output=dem_filled)

# ----------------------------------------------------
# STEP 2: FLOW TOPOLOGY & STREAM EXTRACTION
# ----------------------------------------------------
print("\nStep 2a: Calculating D8 Flow Direction...")
wbt.d8_pointer(dem=dem_filled, output=fdr)

print("Step 2b: Calculating D8 Flow Accumulation...")
wbt.d8_flow_accumulation(i=dem_filled, output=fac)

print("Step 2c: Extracting Stream Network (Threshold = 1000 cells)...")
# Fixed keyword: changed 'i' to 'flow_accum' to match WBT spec exactly
wbt.extract_streams(flow_accum=fac, output=streams, threshold=1000.0)

# ----------------------------------------------------
# STEP 3: HAND MATRIX GENERATION
# ----------------------------------------------------
print("\nStep 3: Generating HAND Relative Elevation Model...")
# Verified keywords: 'dem', 'streams', and 'output' match the WBT spec exactly
wbt.elevation_above_stream(dem=dem_filled, streams=streams, output=hand)

# ----------------------------------------------------
# STEP 4: PARSE HYDROGRAPH & CALCULATE FLOOD STAGE
# ----------------------------------------------------
print("\nStep 4: Extracting Peak Hydrograph Discharge...")
df = pd.read_csv(csv_hydro)
clean_flow = df["Discharge_CFS"].dropna()
if clean_flow.empty:
    raise ValueError("The Discharge_CFS column contains no valid numeric data.")

peak_cfs = clean_flow.max()
peak_cms = peak_cfs * 0.0283168

# Channel cross-section geometry parameters
channel_width = 80.0  
manning_n = 0.045      
channel_slope = 0.001  

estimated_stage = ((peak_cms * manning_n) / (channel_width * np.sqrt(channel_slope))) ** (3/5)
print(f" -> Found Peak Discharge: {peak_cfs:,.2f} CFS")
print(f" -> Calculated Hydraulic Flood Stage Height: {estimated_stage:.2f} meters")

# ----------------------------------------------------
# STEP 5: FLOOD INUNDATION MATRIX ARRAY MAPPING
# ----------------------------------------------------
print(f"\nStep 5: Mapping flood depth array mask to {output_flood_map}...")

with rasterio.open(hand) as src:
    hand_array = src.read(1)
    meta = src.meta.copy()
    nodata_val = src.nodata
    
    flood_depth = np.zeros_like(hand_array, dtype=np.float32)
    valid_mask = (hand_array != nodata_val) if nodata_val is not None else np.ones_like(hand_array, dtype=bool)
    flooded_cells = valid_mask & (hand_array <= estimated_stage)
    
    flood_depth[flooded_cells] = estimated_stage - hand_array[flooded_cells]
    flood_depth[~flooded_cells] = 0.0
    
    meta.update(dtype=rasterio.float32, nodata=0.0)
    with rasterio.open(output_flood_map, "w", **meta) as dst:
        dst.write(flood_depth, 1)

print("\n=============================================")
print("PROCESS COMPLETED SUCCESSFULLY!")
print(f"Generated File: {output_flood_map}")
print("=============================================")