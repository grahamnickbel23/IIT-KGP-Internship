import os
import glob
import pandas as pd
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

# ----------------------------------------------------
# TASK 1: Reproject DEM from Degrees to Meters (UTM 14N)
# ----------------------------------------------------
src_dem = "Guadalupe_Actual_DEM.tif"
dst_dem = "Guadalupe_Projected_DEM.tif"
target_crs = "EPSG:32614"  # UTM Zone 14N (Standard for Guadalupe River area)

print("--- REPROJECTING DEM TO METRIC UNITS ---")
if os.path.exists(src_dem):
    with rasterio.open(src_dem) as src:
        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds
        )
        kwargs = src.meta.copy()
        kwargs.update({
            'crs': target_crs,
            'transform': transform,
            'width': width,
            'height': height
        })

        with rasterio.open(dst_dem, 'w', **kwargs) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear
                )
    print(f"Success! Saved projected metric DEM to: {dst_dem}")
else:
    print(f"Error: {src_dem} not found!")

print("\n--- SCANNING FOR HYDROGRAPH FILE ---")
# Let's search for whatever matches your 50 years file name
matching_files = glob.glob("*50_Years*")
print(f"Files found matching '50_Years': {matching_files}")

if matching_files:
    target_file = matching_files[0]
    print(f"Attempting to read file structural headers for: {target_file}")
    try:
        # Checking if it's readable as a text/csv spreadsheet
        df = pd.read_csv(target_file)
        print("Successfully read file! Column names are:")
        print(list(df.columns))
        print("\nFirst 3 rows of data:")
        print(df.head(3))
    except Exception as e:
        print(f"Could not parse file automatically as CSV: {e}")
        print("Please check if the extension in your directory is exactly '.csv' or '.py'")
else:
    print("No files matching '*50_Years*' found in this active folder.")