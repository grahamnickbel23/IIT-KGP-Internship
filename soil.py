import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

# Define paths
raster_path = "Guadalupe_Soil_Map.tif"
output_image_path = "Guadalupe_Soil_Distribution_Map_test.png"

print("=" * 60)
print(" 🔍 STAGE 1: RUNNING RASTER HEALTH & INTEGRITY CHECK")
print("=" * 60)

# 1. Check if the file physically exists
if not os.path.exists(raster_path):
    print(f"❌ ERROR: The file '{raster_path}' was not found in this directory.")
    print("Please verify your working directory or file placement.")
    exit()

try:
    # Open the soil raster map
    with rasterio.open(raster_path) as src:
        soil_array = src.read(1)  # Read the first band
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
        width = src.width
        height = src.height
        total_pixels = width * height
        crs = src.crs
        nodata_val = src.nodata

    print(f"✅ File loaded successfully!")
    print(f"   - Dimensions: {width} x {height} ({total_pixels:,} total pixels)")
    print(f"   - Coordinate System (CRS): {crs}")
    print(f"   - Default NoData Value: {nodata_val}")
    print("-" * 60)

    # 2. Check for "Blank/Empty Map" issues
    min_val = np.min(soil_array)
    max_val = np.max(soil_array)
    unique_classes = np.unique(soil_array)
    
    print(f"📊 Matrix Pixel Value Analysis:")
    print(f"   - Minimum pixel value found: {min_val}")
    print(f"   - Maximum pixel value found: {max_val}")
    print(f"   - Total unique pixel codes found: {len(unique_classes)}")

    if min_val == max_val:
        print(f"\n❌ ALERT: The soil map file is completely BLANK! All pixels are initialized to {min_val}.")
        print("   The script will stop here because there is no spatial data to map.")
        exit()

    # 3. Handle background / NoData values (masking out 0 or defined NoData)
    # If the file has a specific nodata value, we use that; otherwise we mask 0
    mask_target = nodata_val if nodata_val is not None else 0
    masked_soil = np.ma.masked_equal(soil_array, mask_target)
    
    # Extract only valid data points for distribution calculations
    valid_pixels = soil_array[soil_array != mask_target]
    
    if len(valid_pixels) == 0:
        print("\n❌ ALERT: This file contains zero valid soil data points (all background).")
        exit()

    data_percentage = (len(valid_pixels) / total_pixels) * 100
    print(f"   - Valid Basin Soil Pixels: {len(valid_pixels):,} ({data_percentage:.2f}% coverage)")
    print("✅ INTEGRITY CHECK PASSED: Spatial structures detected successfully!")
    print("-" * 60)

    print(" 📊 STAGE 2: PROCESSING GEOLOGICAL DISTRIBUTION & GENERATING PLOT")
    print("-" * 60)

    # 4. Define custom color map configurations for your Soil Classes
    # Class 101234 -> Clay Soil (Dark Brown)
    # Class 201234 -> Sandy Soil (Gold/Yellow)
    # Class 301234 -> Mud / Silt Soil (Steel Blue/Grey)
    colors = ['#8B5A2B', '#E3A857', '#4A708B'] 
    cmap = mcolors.ListedColormap(colors)

    # Set boundaries tightly around your unique IDs to assign colors perfectly
    bounds = [100000, 200000, 300000, 400000]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    # 5. Initialize Map Figure
    fig, ax = plt.subplots(figsize=(11, 8.5))

    # Plot the raster with extent and color mapping
    im = ax.imshow(masked_soil, cmap=cmap, norm=norm, extent=extent)

    # 6. Build the Descriptive Legend using standard Patch objects (fixes line artifacts)
    labels = [
        'Clay Soil (Class 101234 - 47.86%)', 
        'Sandy Soil (Class 201234 - 28.55%)', 
        'Mud / Silt Soil (Class 301234 - 23.59%)'
    ]
    
    legend_patches = [
        mpatches.Patch(color=colors[i], label=labels[i]) 
        for i in range(len(colors))
    ]
    
    ax.legend(
        handles=legend_patches, 
        loc='lower left', 
        facecolor='white', 
        framealpha=0.95,
        edgecolor='#cccccc',
        fontsize=10.5
    )

    # 7. Layout Enhancements (Titles, Axis, Grid lines)
    plt.title("Guadalupe Basin Soil Map Distribution", fontsize=15, fontweight='bold', pad=15)
    plt.xlabel("X Coordinates (meters/degrees)", fontsize=11, labelpad=8)
    plt.ylabel("Y Coordinates (meters/degrees)", fontsize=11, labelpad=8)
    plt.grid(True, linestyle='--', alpha=0.5, color='#aaaaaa')

    # Save output image high-resolution file
    plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
    print(f"💾 Success! High-res distribution map saved directly to: {output_image_path}")
    print("👉 Displaying interactive UI window. Close the window to safely stop execution.")
    print("=" * 60)

    # Show map to the screen
    plt.show()

except Exception as e:
    print(f"\n❌ CRITICAL SYSTEM FAULT while reading file contents: {str(e)}")
    print("Please check your spatial packages configuration.")