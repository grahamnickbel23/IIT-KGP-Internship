import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import rasterio
from rasterio.plot import show

# 1. DEFINE PATHS
flood_map_path = "Guadalupe_Flood_Depth_50Y.tif"
dem_path = "Guadalupe_Projected_DEM.tif"
output_image_path = "Guadalupe_Flood_Map_Visualization.png"

print("=============================================")
print("GENERATING GEOSPATIAL VISUALIZATION PLOT")
print("=============================================\n")

# Read the Flood Depth Array
with rasterio.open(flood_map_path) as flood_src:
    flood_depth = flood_src.read(1)
    flood_extent = flood_src.bounds
    nodata_val = flood_src.nodata

# Read the Background DEM for Hillshade/Context mapping
with rasterio.open(dem_path) as dem_src:
    dem_array = dem_src.read(1)
    # Filter out anomalously low values for clean visual rendering
    dem_array[dem_array < 0] = np.nan 

# Clean up dry cells (0 depth or nodata values) for transparent overlay mapping
flood_masked = np.ma.masked_where((flood_depth <= 0.05) | (flood_depth == nodata_val), flood_depth)

# Set up matplotlib figure canvas layout
fig, ax = plt.subplots(figsize=(12, 10), dpi=300)

print("Plotting topographic base layers...")
# 1. Plot background elevation grid terrain map as context foundation (Grayscale)
dem_plot = ax.imshow(dem_array, cmap='gist_earth', extent=[flood_extent.left, flood_extent.right, flood_extent.bottom, flood_extent.top], alpha=0.5)

print("Overlaying flood depth layers...")
# 2. Define custom hydrodynamic flood colors scaling from light blue up to deep purple-blue
flood_cmap = mcolors.LinearSegmentedColormap.from_list("FloodDepth", ["#70b5ff", "#0048ff", "#000a66", "#3b0066"])

# Plot the transparent flood layer on top of background terrain maps
flood_plot = ax.imshow(flood_masked, cmap=flood_cmap, extent=[flood_extent.left, flood_extent.right, flood_extent.bottom, flood_extent.top], vmin=0.1, vmax=12.12)

# Add custom descriptive styling labels
ax.set_title("Guadalupe River Basin - 50-Year Flood Inundation Map\n(Peak Discharge: 127,000 CFS | Max Stage: 12.12m)", fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Easting (Meters - UTM Zone 14N)", fontsize=10, labelpad=8)
ax.set_ylabel("Northing (Meters)", fontsize=10, labelpad=8)
ax.grid(True, linestyle="--", alpha=0.3, color="gray")

# Add a polished thematic color bar tracker array indicator
cbar = fig.colorbar(flood_plot, ax=ax, orientation='vertical', shrink=0.7, pad=0.03)
cbar.set_label('Water Inundation Depth (Meters)', fontsize=11, fontweight='bold', labelpad=10)
cbar.ax.tick_params(labelsize=9)

# ----------------------------------------------------
# ADD CARTOGRAPHIC ELEMENTS: NORTH ARROW & SCALE
# ----------------------------------------------------
# Simple North Arrow placement logic loops
x_arrow = flood_extent.right - (flood_extent.right - flood_extent.left) * 0.08
y_arrow = flood_extent.top - (flood_extent.top - flood_extent.bottom) * 0.08
ax.text(x_arrow, y_arrow, "▲\nN", fontsize=16, fontweight='bold', ha='center', va='center', bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.3'))

# Simple Scale Bar estimation calculation indicators
scale_len_meters = 5000  # 5 Kilometer bar length marker
x_scale = flood_extent.left + (flood_extent.right - flood_extent.left) * 0.05
y_scale = flood_extent.bottom + (flood_extent.top - flood_extent.bottom) * 0.05
ax.plot([x_scale, x_scale + scale_len_meters], [y_scale, y_scale], color='black', linewidth=3)
ax.text(x_scale + (scale_len_meters / 2), y_scale + (flood_extent.top - flood_extent.bottom) * 0.015, "5 km", fontsize=10, fontweight='bold', ha='center')

# Tight layout sizing parameter controls
plt.tight_layout()

# Save final graphic output to file directory
plt.savefig(output_image_path, bbox_inches='tight')
print(f"\nSuccess! Saved clean final publication map asset to: {output_image_path}")
plt.show()