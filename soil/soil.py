import math
import urllib.request
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from PIL import Image

# Define input path
file_path = "Guadalupe_Soil_Map.tif"

# Helper functions to convert Lat/Lon to OpenStreetMap tile coordinates
def lonlat_to_tile(lon, lat, zoom):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.log(math.tan(lat_rad) + (1 / math.cos(lat_rad))) / math.pi) / 2.0 * n)
    return xtile, ytile

def tile_to_lonlat(x, y, zoom):
    n = 2.0 ** zoom
    lon_deg = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
    lat_deg = math.degrees(lat_rad)
    return lon_deg, lat_deg

print("=" * 60)
print(" 🔍 RUNNING RASTER INTEGRITY & STATS EXTRACTION")
print("=" * 60)

with rasterio.open(file_path) as src:
    # 1. Read data and coordinates
    soil_matrix = src.read(1)
    bounds = src.bounds
    
    # 2. Calculate dynamic percentages for the legend based on EXACT classes
    pixel_clay = np.sum(soil_matrix == 365053)
    pixel_sandy = np.sum(soil_matrix == 363495)
    pixel_mud = np.sum(soil_matrix == 2991932)
    
    total_valid_pixels = pixel_clay + pixel_sandy + pixel_mud
    
    pct_clay = (pixel_clay / total_valid_pixels) * 100 if total_valid_pixels > 0 else 0
    pct_sandy = (pixel_sandy / total_valid_pixels) * 100 if total_valid_pixels > 0 else 0
    pct_mud = (pixel_mud / total_valid_pixels) * 100 if total_valid_pixels > 0 else 0

    print(f"Clay Soil: {pct_clay:.2f}%")
    print(f"Sandy Soil: {pct_sandy:.2f}%")
    print(f"Mud/Silt Soil: {pct_mud:.2f}%")
    print("----------------------------------------\n")
    print("Downloading background map layout tiles and generating PNG...")

    # 3. Reclassify matrix data (0 = Transparent Background)
    visual_map = np.zeros_like(soil_matrix, dtype=np.uint8)
    visual_map[soil_matrix == 365053] = 1  # Clay
    visual_map[soil_matrix == 363495] = 2  # Sandy
    visual_map[soil_matrix == 2991932] = 3  # Mud/Silt

    # 4. Transform Metric Bounding Coordinates to true Lat/Lon Degrees
    lon_min, lat_min, lon_max, lat_max = transform_bounds(src.crs, "EPSG:4326", bounds.left, bounds.bottom, bounds.right, bounds.top)
    
    # 5. Fetch and stitch background OpenStreetMap map tiles dynamically
    zoom = 9
    x0, y0 = lonlat_to_tile(lon_min, lat_max, zoom)
    x1, y1 = lonlat_to_tile(lon_max, lat_min, zoom)
    
    x1, y1 = max(x0, x1), max(y0, y1)
    
    tile_width = 256
    stitched_img = Image.new('RGB', ((x1 - x0 + 1) * tile_width, (y1 - y0 + 1) * tile_width))
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            url = f"https://tile.openstreetmap.org/{zoom}/{x}/{y}.png"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req) as response:
                    tile_img = Image.open(response)
                    stitched_img.paste(tile_img, ((x - x0) * tile_width, (y - y0) * tile_width))
            except Exception:
                tile_img = Image.new('RGB', (tile_width, tile_width), color='#e0e0e0')
                stitched_img.paste(tile_img, ((x - x0) * tile_width, (y - y0) * tile_width))

    bg_lon_min, bg_lat_max = tile_to_lonlat(x0, y0, zoom)
    bg_lon_max, bg_lat_min = tile_to_lonlat(x1 + 1, y1 + 1, zoom)
    bg_extent = [bg_lon_min, bg_lon_max, bg_lat_min, bg_lat_max]

    # 6. Define Custom Color Scheme (Added 'dd' for background visibility)
    colors = [
        "#00000000",  # 0: Transparent background
        "#8B5A2Bdd",  # 1: Clay Soil (Dark Brown)
        "#E3A857dd",  # 2: Sandy Soil (Gold/Yellow)
        "#4A708Bdd",  # 3: Mud / Silt Soil (Steel Blue/Grey)
    ]
    cmap = plt.cm.colors.ListedColormap(colors)

    # 7. Initialize Plot & Assemble Layers
    fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')
    
    ax.imshow(np.array(stitched_img), extent=bg_extent, origin="upper", zorder=1)
    extent_raster = [lon_min, lon_max, lat_min, lat_max]
    
    # Overlay the reclassified soil map
    ax.imshow(visual_map, cmap=cmap, extent=extent_raster, origin="upper", vmin=0, vmax=3, zorder=2)

    # Set precise axis span to match previous LULC styling
    ax.set_xlim(-99.80, -96.70)
    ax.set_ylim(28.40, 30.60)

    # 8. Coordinate Grid & Tick Label Configuration (4-sided, 0.500 degree spacing)
    ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5, alpha=0.5, zorder=3)
    
    ax.tick_params(axis='both', which='major', labelsize=9, 
                   bottom=True, top=True, left=True, right=True,
                   labelbottom=True, labeltop=True, labelleft=True, labelright=True)
    
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.500))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.500))
    
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

    # 9. GIS Subdivided Scale Bar Layout (Shifted left to -98.000)
    scale_50km = 0.45  
    scale_25km = scale_50km / 2
    
    x_base = -98.000
    y_base = 28.52
    bar_height = 0.03

    # Segment 1 (0 to 25 km): Black Block
    rect1 = mpatches.Rectangle((x_base, y_base), scale_25km, bar_height, edgecolor='black', facecolor='black', zorder=5)
    ax.add_patch(rect1)
    
    # Segment 2 (25 to 50 km): White Block
    rect2 = mpatches.Rectangle((x_base + scale_25km, y_base), scale_25km, bar_height, edgecolor='black', facecolor='white', zorder=5)
    ax.add_patch(rect2)

    # Add Scale labels
    label_y = y_base + bar_height * 1.3
    ax.text(x_base, label_y, "0", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)
    ax.text(x_base + scale_25km, label_y, "25", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)
    ax.text(x_base + scale_50km, label_y, "50 km", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)

    # 10. Clean, Minimalist GIS North Arrow (Top-Right)
    x_arrow = -96.95
    y_arrow = 30.45
    
    ax.annotate('', xy=(x_arrow, y_arrow), xytext=(x_arrow, y_arrow - 0.08),
                arrowprops=dict(arrowstyle="->", lw=2, color='black'), zorder=6)
    ax.text(x_arrow, y_arrow - 0.11, "N", ha='center', va='center', 
            color='black', fontname="Times New Roman", weight='bold', fontsize=14, zorder=6)

    # 11. Dynamic Map Legend Setup
    labels = [
        f"Degola clay loam, occasionally flooded", 
        f"Gaddy fine sand, frequently flooded, siliceous variant", 
        f"Bonedraw occasionally flooded-Mudgedraw complex"
    ]
    patches = [mpatches.Patch(color=colors[i], label=labels[i-1]) for i in range(1, 4)]
    legend = ax.legend(handles=patches, title="Soil Class", title_fontsize=11, loc="lower left", fontsize=10, framealpha=0.9, facecolor='white')
    legend.set_zorder(10)

    # 12. Map Title (Times New Roman)
    plt.title("Guadalupe River Basin Soil Map", 
              fontname="Times New Roman", fontsize=16, weight='bold', pad=25)

    # Save Layout directly as a PNG image
    output_filename = "Guadalupe_Soil_Distribution_Final_01.png"
    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    print(f"\nSuccess! Complete map saved directly to your folder as a PNG: {output_filename}")
    plt.show()