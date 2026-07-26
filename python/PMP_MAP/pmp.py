import os
import math
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.colors import BoundaryNorm
from PIL import Image

# ==========================================================
# GLOBAL FONT CONFIGURATION (Forces Times New Roman Everything)
# ==========================================================
plt.rcParams["font.family"] = "Times New Roman"

# ==========================================================
# OPENSTREETMAP HELPER FUNCTIONS
# ==========================================================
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

# ==========================================================
# INPUT / OUTPUT
# ==========================================================
# Pointing to your newly clipped CSV data
INPUT_CSV = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python\canyon_pmp_clipped.csv"
OUTPUT_DIR = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python\PMP_MAP"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# READ CSV & SETTINGS
# ==========================================================
df = pd.read_csv(INPUT_CSV)
INTERVAL = 0.04

# Dynamically calculate the map extents to perfectly frame the Canyon Dam Watershed
buffer_x = (df["POINT_X"].max() - df["POINT_X"].min()) * 0.10
buffer_y = (df["POINT_Y"].max() - df["POINT_Y"].min()) * 0.10

LON_MIN = df["POINT_X"].min() - buffer_x
LON_MAX = df["POINT_X"].max() + buffer_x
LAT_MIN = df["POINT_Y"].min() - buffer_y
LAT_MAX = df["POINT_Y"].max() + buffer_y

# Increased zoom level for higher resolution on a smaller sub-basin
ZOOM = 11

# Filter for the exact requested durations
duration_map = {
    "PMP_01": "1h",
    "PMP_03": "3h",
    "PMP_06": "6h",
    "PMP_12": "12h",
    "PMP_24": "24h",
    "PMP_48": "48h",
    "PMP_72": "72h"
}

# ==========================================================
# 1. FETCH BACKGROUND MAP TILES
# ==========================================================
print("=" * 60)
print(" 🔍 DOWNLOADING OPENSTREETMAP BACKGROUND TILES")
print("=" * 60)

x0, y0 = lonlat_to_tile(LON_MIN, LAT_MAX, ZOOM)
x1, y1 = lonlat_to_tile(LON_MAX, LAT_MIN, ZOOM)
x1, y1 = max(x0, x1), max(y0, y1)

tile_width = 256
stitched_img = Image.new('RGB', ((x1 - x0 + 1) * tile_width, (y1 - y0 + 1) * tile_width))
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

for x in range(x0, x1 + 1):
    for y in range(y0, y1 + 1):
        url = f"https://tile.openstreetmap.org/{ZOOM}/{x}/{y}.png"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req) as response:
                tile_img = Image.open(response)
                stitched_img.paste(tile_img, ((x - x0) * tile_width, (y - y0) * tile_width))
        except Exception:
            tile_img = Image.new('RGB', (tile_width, tile_width), color='#e0e0e0')
            stitched_img.paste(tile_img, ((x - x0) * tile_width, (y - y0) * tile_width))

bg_lon_min, bg_lat_max = tile_to_lonlat(x0, y0, ZOOM)
bg_lon_max, bg_lat_min = tile_to_lonlat(x1 + 1, y1 + 1, ZOOM)
bg_extent = [bg_lon_min, bg_lon_max, bg_lat_min, bg_lat_max]

# ==========================================================
# 2. PROCESS AND PLOT PMP DOT MAPS
# ==========================================================
for col, duration_label in duration_map.items():
    if col not in df.columns:
        print(f"Skipping {duration_label}: Column '{col}' not found in CSV.")
        continue

    print(f"Processing {col} as {duration_label}...")

    values = df[col].dropna()
    vmin, vmax = values.min(), values.max()
    lower = np.floor(vmin / INTERVAL) * INTERVAL
    upper = np.ceil(vmax / INTERVAL) * INTERVAL
    bounds = np.arange(lower, upper + INTERVAL, INTERVAL)
    n_classes = len(bounds) - 1

    cmap = plt.get_cmap("turbo", n_classes)
    norm = BoundaryNorm(bounds, cmap.N)

    # Initialize Plot Setup
    fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')

    # A) Add OpenStreetMap Background
    ax.imshow(np.array(stitched_img), extent=bg_extent, origin="upper", zorder=1)

    # B) Overlay PMP Scatter Dots (Dot Map)
    sc = ax.scatter(
        df["POINT_X"],
        df["POINT_Y"],
        c=df[col],
        cmap=cmap,
        norm=norm,
        s=40, # Increased dot size slightly for better visibility on zoomed map
        marker="s", # Changed to square to mimic grid cells
        edgecolors="none",
        zorder=2,
        alpha=0.85
    )

    # C) Set precise axis span
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)

    # D) Coordinate Grid & Tick Label Configuration
    ax.grid(True, which='both', color='black', linestyle=':', linewidth=0.6, alpha=0.5, zorder=3)
    ax.tick_params(axis='both', which='major', labelsize=10, 
                   bottom=True, top=True, left=True, right=True,
                   labelbottom=True, labeltop=True, labelleft=True, labelright=True)
    
    # Adjust tick density based on the smaller extent
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.200))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.200))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f°'))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f°'))

    # E) GIS Subdivided Scale Bar Layout (Dynamic Placement)
    # 20 km is roughly 0.207 degrees at this latitude
    scale_20km = 0.207  
    scale_10km = scale_20km / 2
    
    # Position in bottom left corner relative to the current view
    x_base = LON_MIN + (LON_MAX - LON_MIN) * 0.05
    y_base = LAT_MIN + (LAT_MAX - LAT_MIN) * 0.05
    bar_height = (LAT_MAX - LAT_MIN) * 0.015

    rect1 = mpatches.Rectangle((x_base, y_base), scale_10km, bar_height, edgecolor='black', facecolor='black', zorder=5)
    ax.add_patch(rect1)
    rect2 = mpatches.Rectangle((x_base + scale_10km, y_base), scale_10km, bar_height, edgecolor='black', facecolor='white', zorder=5)
    ax.add_patch(rect2)

    label_y = y_base + bar_height * 1.5
    ax.text(x_base, label_y, "0", ha='center', va='bottom', color='black', weight='bold', fontsize=10, zorder=6)
    ax.text(x_base + scale_10km, label_y, "10", ha='center', va='bottom', color='black', weight='bold', fontsize=10, zorder=6)
    ax.text(x_base + scale_20km, label_y, "20 km", ha='center', va='bottom', color='black', weight='bold', fontsize=10, zorder=6)

    # F) GIS North Arrow (Dynamic Placement Top-Right)
    x_arrow = LON_MAX - (LON_MAX - LON_MIN) * 0.05
    y_arrow = LAT_MAX - (LAT_MAX - LAT_MIN) * 0.05
    arrow_len = (LAT_MAX - LAT_MIN) * 0.04
    
    ax.annotate('', xy=(x_arrow, y_arrow), xytext=(x_arrow, y_arrow - arrow_len),
                arrowprops=dict(arrowstyle="->", lw=2.5, color='black'), zorder=6)
    ax.text(x_arrow, y_arrow - (arrow_len * 1.4), "N", ha='center', va='center', 
            color='black', weight='bold', fontsize=16, zorder=6)

    # G) Add Colorbar for the Dots
    cbar = plt.colorbar(sc, ax=ax, boundaries=bounds, shrink=0.75, pad=0.08)
    cbar.set_label(f"{duration_label} PMP (inches)", weight='bold', fontsize=12)

    # H) Map Title & Axis Labels
    plt.title(f"{duration_label} Probable Maximum Precipitation (PMP) - Canyon Dam Watershed", 
              fontsize=18, weight='bold', pad=25)
              
    ax.set_xlabel("Longitude", fontsize=12, weight='bold', labelpad=10)
    ax.set_ylabel("Latitude", fontsize=12, weight='bold', labelpad=10)
    ax.set_aspect("equal")

    # I) Save Output
    output_file = os.path.join(OUTPUT_DIR, f"{duration_label}_PMP_CanyonDam.png")
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

print("\nSuccess! All PMP maps have been generated in the PMP_MAP directory.")