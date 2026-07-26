import os
import math
import urllib.request
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from PIL import Image

# Force ALL map text to Times New Roman globally
plt.rcParams['font.family'] = 'Times New Roman'

file_path = "Guadalupe_LULC_Final.tif"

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

with rasterio.open(file_path) as src:
    # 1. Read data and coordinates
    lulc_matrix = src.read(1)
    bounds = src.bounds
    
    pixel_width = abs(src.transform[0])
    pixel_height = abs(src.transform[4])
    pixel_area_km2 = (pixel_width * pixel_height) / 1_000_000

    print("--- EXTRACTING LAND COVER STATISTICS (9 CLASSES) ---")
    categories = {
        "Water": [11],
        "Developed Areas": [21, 22, 23, 24],
        "Bare Land": [31],
        "Forest": [41, 42, 43],
        "Shrubland": [52],
        "Grassland": [71],
        "Pasture/Hay": [81],
        "Cultivated Crops": [82],
        "Wetlands": [90, 95]
    }

    for name, codes in categories.items():
        pixel_count = np.isin(lulc_matrix, codes).sum()
        total_area = pixel_count * pixel_area_km2
        print(f"{name}: {total_area:.2f} sq km")

    print("----------------------------------------\n")
    print("Downloading background map layout tiles and generating PNG...")

    # 2. Reclassify matrix data (0 = Transparent Background)
    visual_map = np.zeros_like(lulc_matrix, dtype=np.uint8)
    visual_map[np.isin(lulc_matrix, [11])] = 1             # 1: Water
    visual_map[np.isin(lulc_matrix, [21, 22, 23, 24])] = 2 # 2: Developed Areas
    visual_map[np.isin(lulc_matrix, [31])] = 3             # 3: Bare Land
    visual_map[np.isin(lulc_matrix, [41, 42, 43])] = 4     # 4: Forest
    visual_map[np.isin(lulc_matrix, [52])] = 5             # 5: Shrubland
    visual_map[np.isin(lulc_matrix, [71])] = 6             # 6: Grassland
    visual_map[np.isin(lulc_matrix, [81])] = 7             # 7: Pasture/Hay
    visual_map[np.isin(lulc_matrix, [82])] = 8             # 8: Cultivated Crops
    visual_map[np.isin(lulc_matrix, [90, 95])] = 9         # 9: Wetlands

    # 3. Transform Metric Bounding Coordinates to true Lat/Lon Degrees
    lon_min, lat_min, lon_max, lat_max = transform_bounds(src.crs, "EPSG:4326", bounds.left, bounds.bottom, bounds.right, bounds.top)
    
    # 4. Fetch and stitch background OpenStreetMap map tiles dynamically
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

    # 5. Define Custom Color Scheme
    colors = [
        "#00000000",  # 0: Transparent background
        "#1f77b4dd",  # 1: Water (Blue)
        "#d62728dd",  # 2: Developed Areas (Red)
        "#c7c7c7dd",  # 3: Bare Land (Grey)
        "#2ca02cdd",  # 4: Forest (Dark Green)
        "#bcbd22dd",  # 5: Shrubland (Olive)
        "#98df8add",  # 6: Grassland (Light Green)
        "#ffbb78dd",  # 7: Pasture/Hay (Light Orange/Gold)
        "#ff7f0edd",  # 8: Cultivated Crops (Orange)
        "#17becfdd",  # 9: Wetlands (Cyan/Light Blue)
    ]
    cmap = plt.cm.colors.ListedColormap(colors)

    # 6. Initialize Plot & Assemble Layers
    fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')
    
    ax.imshow(np.array(stitched_img), extent=bg_extent, origin="upper", zorder=1)
    extent_raster = [lon_min, lon_max, lat_min, lat_max]
    
    ax.imshow(visual_map, cmap=cmap, extent=extent_raster, origin="upper", vmin=0, vmax=9, zorder=2)

    # Set precise axis span
    ax.set_xlim(-99.80, -96.70)
    ax.set_ylim(28.40, 30.60)

    # 7. Coordinate Grid & Tick Label Configuration
    ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5, alpha=0.5, zorder=3)
    
    ax.tick_params(axis='both', which='major', labelsize=9,
                   bottom=True, top=True, left=True, right=True,
                   labelbottom=True, labeltop=True, labelleft=True, labelright=True)
    
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.500))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.500))
    
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

    # 8. GIS Subdivided Scale Bar Layout
    scale_50km = 0.45  
    scale_25km = scale_50km / 2
    
    x_base = -98.000
    y_base = 28.52
    bar_height = 0.03

    rect1 = mpatches.Rectangle((x_base, y_base), scale_25km, bar_height, edgecolor='black', facecolor='black', zorder=5)
    ax.add_patch(rect1)
    
    rect2 = mpatches.Rectangle((x_base + scale_25km, y_base), scale_25km, bar_height, edgecolor='black', facecolor='white', zorder=5)
    ax.add_patch(rect2)

    label_y = y_base + bar_height * 1.3
    ax.text(x_base, label_y, "0", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6, fontname="Times New Roman")
    ax.text(x_base + scale_25km, label_y, "25", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6, fontname="Times New Roman")
    ax.text(x_base + scale_50km, label_y, "50 km", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6, fontname="Times New Roman")

    # 9. Clean, Minimalist GIS North Arrow
    x_arrow = -96.95
    y_arrow = 30.45
    
    ax.annotate('', xy=(x_arrow, y_arrow), xytext=(x_arrow, y_arrow - 0.08),
                arrowprops=dict(arrowstyle="->", lw=2, color='black'), zorder=6)
    ax.text(x_arrow, y_arrow - 0.11, "N", ha='center', va='center',
            color='black', fontname="Times New Roman", weight='bold', fontsize=14, zorder=6)

    # 10. Map Legend Setup
    labels = [
        "Water", "Developed Areas", "Bare Land", "Forest",
        "Shrubland", "Grassland", "Pasture/Hay", "Cultivated Crops", "Wetlands"
    ]
    patches = [mpatches.Patch(color=colors[i], label=labels[i-1]) for i in range(1, 10)]
    
    ax.legend(handles=patches, loc="lower left", fontsize=10, framealpha=0.9, facecolor='white', title="Land Cover Categories", title_fontsize=12).set_zorder(10)

    # 11. Map Title
    plt.title("Guadalupe River Basin LULC Map",
              fontname="Times New Roman", fontsize=16, weight='bold', pad=25)

    # ==========================================
    # UPDATED SECTION: Save to specific folder
    # ==========================================
    
    # Define the exact folder you requested (using a raw string 'r' to handle backslashes correctly)
    save_folder = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\lulc"
    
    # Create the folder if it doesn't already exist to prevent errors
    os.makedirs(save_folder, exist_ok=True)
    
    # Combine the folder path and the file name
    output_filename = os.path.join(save_folder, "Guadalupe_LULC_Map.png")
    
    # Save Layout
    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    print(f"\nSuccess! Complete map saved directly to: {output_filename}")
    plt.show()