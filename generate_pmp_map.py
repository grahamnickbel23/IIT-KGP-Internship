import os
import numpy as np
import pandas as pd
import rasterio
from scipy.interpolate import griddata

print("--- Steps 3 & 4: Interpolating and Masking Spatial PMP Map ---")

pmp_csv = "Guadalupe_Station_PMP.csv"
dem_tiff = "Guadalupe_Actual_DEM.tif"
output_tiff = "Guadalupe_PMP_Spatial_Map.tif"

# Verify all required data prerequisites exist
if not os.path.exists(pmp_csv) or not os.path.exists(dem_tiff):
    print("Error: Missing required files. Please ensure Step 2 was run and 'Guadalupe_Actual_DEM.tif' is present.")
else:
    # 1. Load the calculated station point PMP values
    df_pmp = pd.read_csv(pmp_csv)
    points_lon = df_pmp['Longitude'].values
    points_lat = df_pmp['Latitude'].values
    values_pmp = df_pmp['PMP_mm'].values
    
    print("Loading Guadalupe Basin DEM spatial template...")
    # 2. Read the DEM metadata framework
    with rasterio.open(dem_tiff) as src:
        dem_data = src.read(1)
        meta = src.meta.copy()
        transform = src.transform
        width = src.width
        height = src.height

    print(f"Grid Size: {width} x {height} pixels. Generating coordinate grid matrix...")
    # 3. Create coordinate axes arrays using the DEM's affine transform
    lon_axis = transform[2] + np.arange(width) * transform[0]
    lat_axis = transform[5] + np.arange(height) * transform[4]
    grid_lon, grid_lat = np.meshgrid(lon_axis, lat_axis)
    
    print("Stretching point data into a continuous spatial surface (Interpolation)...")
    # 4. Perform rapid linear surface interpolation inside the station bounds
    pmp_grid = griddata((points_lon, points_lat), values_pmp, (grid_lon, grid_lat), method='linear')
    
    # Fill remaining exterior corner pixels using nearest-neighbor interpolation
    nan_mask = np.isnan(pmp_grid)
    if np.any(nan_mask):
        pmp_nearest = griddata((points_lon, points_lat), values_pmp, (grid_lon, grid_lat), method='nearest')
        pmp_grid[nan_mask] = pmp_nearest[nan_mask]
        
    print("Masking non-basin areas to isolate the Guadalupe catchment...")
    # 5. Automatically detect background values from the top-left corner
    bg_mask_value = dem_data[0, 0]
    
    # Establish a clean standardized NoData value (-9999) for the background mask
    nodata_val = -9999.0
    pmp_grid[dem_data == bg_mask_value] = nodata_val
    
    # 6. Update raster profile metadata for export
    meta.update(
        dtype=rasterio.float32,
        nodata=nodata_val,
        count=1
    )
    
    print(f"Writing spatial layer to file: '{output_tiff}'...")
    # 7. Write the finished array into a fresh GeoTIFF file
    with rasterio.open(output_tiff, 'w', **meta) as dst:
        dst.write(pmp_grid.astype(rasterio.float32), 1)
        
    print("\n--- Map Generation Complete! ---")
    print(f"Success! Your continuous spatial PMP map has been built: '{output_tiff}'")
    print("You can now open this file directly in QGIS, ArcGIS, or plot it using matplotlib.")