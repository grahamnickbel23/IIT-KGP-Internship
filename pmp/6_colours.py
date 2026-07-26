import os
import math
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.colors import ListedColormap, BoundaryNorm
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
INPUT_CSV = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\pmp\General storm_PMP.csv"
OUTPUT_DIR = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\pmp\pmp_6_colours"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# READ CSV & SETTINGS
# ==========================================================
df = pd.read_csv(INPUT_CSV)
pmp_columns = [c for c in df.columns if c.startswith("PMP_")]

print(f"\nFound {len(pmp_columns)} PMP columns")

# Map Extents based on your Guadalupe Basin styling
LON_MIN, LON_MAX = -99.80, -96.70
LAT_MIN, LAT_MAX = 28.40, 30.60
ZOOM = 9

# ==========================================================
# FIXED 6 COLORS COLORMAP
# ==========================================================
colors = [
    "#08306B",  # Dark Blue
    "#2171B5",  # Blue
    "#41AB5D",  # Green
    "#FDD835",  # Yellow
    "#FB8C00",  # Orange
    "#D73027"   # Red
]
cmap = ListedColormap(colors)

# ==========================================================
# DURATION MAPPING FOR PROFESSIONAL LABELS
# ==========================================================
duration_map = {
    "PMP_01": "1h",
    "PMP_02": "2h",
    "PMP_03": "3h",
    "PMP_06": "6h",
    "PMP_12": "12h",
    "PMP_24": "24h",
    "PMP_48": "48h",
    "PMP_72": "72h"
}

# ==========================================================
# 1. FETCH BACKGROUND MAP TILES (Run once to save time)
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
# 2. GENERATE MAPS WITH INTEGRATED GIS LOOK
# ==========================================================
for col in pmp_columns:
    
    duration_label = duration_map.get(col, col) 
    print(f"Processing {col} as {duration_label}...")

    values = df[col].dropna()
    vmin = values.min()
    vmax = values.max()

    # Dynamic classification slice using your 7 bounds setup
    bounds = np.linspace(vmin, vmax, 7)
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
        s=18,
        marker="o",
        edgecolors="none",
        zorder=2,
        alpha=0.9
    )

    # C) Set precise coordinate window bounds
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)

    # D) 4-Sided Coordinate Grid & Tick Label Configuration
    ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5, alpha=0.5, zorder=3)
    ax.tick_params(axis='both', which='major', labelsize=9, 
                   bottom=True, top=True, left=True, right=True,
                   labelbottom=True, labeltop=True, labelleft=True, labelright=True)
    
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.500))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.500))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

    # E) GIS Subdivided Scale Bar Layout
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
    ax.text(x_base, label_y, "0", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)
    ax.text(x_base + scale_25km, label_y, "25", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)
    ax.text(x_base + scale_50km, label_y, "50 km", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)

    # F) GIS North Arrow (Top-Right)
    x_arrow = -96.95
    y_arrow = 30.45
    ax.annotate('', xy=(x_arrow, y_arrow), xytext=(x_arrow, y_arrow - 0.08),
                arrowprops=dict(arrowstyle="->", lw=2, color='black'), zorder=6)
    ax.text(x_arrow, y_arrow - 0.11, "N", ha='center', va='center', 
            color='black', weight='bold', fontsize=14, zorder=6)

    # G) Discrete Colorbar Setup
    cbar = plt.colorbar(sc, ax=ax, boundaries=bounds, ticks=bounds, shrink=0.75, pad=0.08)
    cbar.set_label(f"{duration_label} PMP for Guadalupe River Basin", weight='bold', fontsize=11)
    cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

    # H) Map Titles & Axis Text Labels
    plt.title(f"{duration_label} Probable Maximum Precipitation (PMP) for Guadalupe River Basin", 
              fontsize=16, weight='bold', pad=25)
              
    ax.set_xlabel("Longitude", fontsize=11)
    ax.set_ylabel("Latitude", fontsize=11)
    ax.set_aspect("equal")

    # I) Customized Output File Target
    output_file = os.path.join(OUTPUT_DIR, f"{duration_label}_PMP_guadalupe.png")
    
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_file}")

print("\n===================================")
print("ALL GIS-STYLE DOT MAPS GENERATED SUCCESSFULLY")
print("===================================")
print(f"Output Folder:\n{OUTPUT_DIR}")