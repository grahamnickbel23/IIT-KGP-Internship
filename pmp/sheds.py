import os
import math
import string
import urllib.request
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import matplotlib.patheffects as pe  # <-- NEW: Used for the text halo outline
from matplotlib.colors import BoundaryNorm
from PIL import Image
from shapely.geometry import Point

# ==========================================================
# GLOBAL FONT & SHAPEFILE CONFIGURATION
# ==========================================================
plt.rcParams["font.family"] = "Times New Roman"
os.environ["SHAPE_RESTORE_SHX"] = "YES"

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

def get_alpha_suffix(n):
    """Converts 0 -> A, 1 -> B, ..., 26 -> AA, 27 -> AB"""
    if n < 26:
        return string.ascii_uppercase[n]
    else:
        return string.ascii_uppercase[n // 26 - 1] + string.ascii_uppercase[n % 26]

# ==========================================================
# INPUT / OUTPUT PATHS & SETTINGS
# ==========================================================
INPUT_CSV = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\pmp\General storm_PMP.csv"

# Shapefile Paths
WATERSHED_SHP = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Watersheds\Watersheds.shp"
SUBWATERSHED_SHP = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Subwatersheds\Subwatersheds.shp"

# Output Directories
OUTPUT_DIR_WS = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\pmp\pmp_grid_watershed"
OUTPUT_DIR_SUBWS = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\pmp\pmp_grid_subwatershed"

os.makedirs(OUTPUT_DIR_WS, exist_ok=True)
os.makedirs(OUTPUT_DIR_SUBWS, exist_ok=True)

INTERVAL = 0.04
LON_MIN, LON_MAX = -99.80, -96.70
LAT_MIN, LAT_MAX = 28.40, 30.60
ZOOM = 9

duration_map = {
    "PMP_01": "1h", "PMP_02": "2h", "PMP_03": "3h",
    "PMP_06": "6h", "PMP_12": "12h", "PMP_24": "24h",
    "PMP_48": "48h", "PMP_72": "72h"
}

# ==========================================================
# 1. READ DATA & GENERATE DYNAMIC LABELS (W1, W1A...)
# ==========================================================
print("Loading CSV and converting to spatial points...")
df = pd.read_csv(INPUT_CSV)
pmp_columns = [c for c in df.columns if c.startswith("PMP_")]

# Convert CSV to GeoDataFrame
geometry = [Point(xy) for xy in zip(df['POINT_X'], df['POINT_Y'])]
points_gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

print("Computing Parent-Child Spatial Labels (W1 -> W1A)...")
# Load and sort Main Watersheds
ws_gdf = gpd.read_file(WATERSHED_SHP).to_crs("EPSG:4326")
ws_gdf['centroid_x'] = ws_gdf.geometry.centroid.x
ws_gdf = ws_gdf.sort_values(by='centroid_x').reset_index(drop=True)
ws_gdf['main_id'] = ["W" + str(i + 1) for i in range(len(ws_gdf))]

# Load and sort Subwatersheds
subws_gdf = gpd.read_file(SUBWATERSHED_SHP).to_crs("EPSG:4326")
subws_gdf['sub_x'] = subws_gdf.geometry.centroid.x

# Spatial Join to link subwatersheds to their parent watershed
sub_centroids = subws_gdf.copy()
sub_centroids.geometry = sub_centroids.geometry.centroid

joined = gpd.sjoin(sub_centroids, ws_gdf[['main_id', 'geometry']], how='left', predicate='intersects')
joined = joined[~joined.index.duplicated(keep='first')]
subws_gdf['main_id'] = joined['main_id']

# Assign dynamic letter IDs (A, B, C) based on West-East sorting
subws_gdf['final_id'] = "Unk"
for main_id, group in subws_gdf.groupby('main_id', dropna=False):
    group = group.sort_values(by='sub_x')
    for i, idx in enumerate(group.index):
        if pd.isna(main_id):
            subws_gdf.at[idx, 'final_id'] = f"U{i+1}"
        else:
            subws_gdf.at[idx, 'final_id'] = f"{main_id}{get_alpha_suffix(i)}"

# ==========================================================
# 2. FETCH BACKGROUND MAP TILES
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
# 3. PLOTTING FUNCTION
# ==========================================================
def generate_pmp_map(col_name, duration_lbl, boundary_gdf, boundary_type, out_dir, label_col, label_fontsize):
    
    # Clip the points to the boundary geometry
    clipped_points = gpd.clip(points_gdf, boundary_gdf)
    
    values = clipped_points[col_name].dropna()
    if values.empty:
        print(f"Skipping {col_name} - no points found inside boundary.")
        return

    vmin, vmax = values.min(), values.max()
    lower = np.floor(vmin / INTERVAL) * INTERVAL
    upper = np.ceil(vmax / INTERVAL) * INTERVAL
    bounds = np.arange(lower, upper + INTERVAL, INTERVAL)
    n_classes = len(bounds) - 1

    cmap = plt.get_cmap("turbo", n_classes)
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')

    # A) Background
    ax.imshow(np.array(stitched_img), extent=bg_extent, origin="upper", zorder=1)

    # B) Plot only the CLIPPED PMP Scatter dots
    sc = ax.scatter(
        clipped_points.geometry.x, 
        clipped_points.geometry.y,
        c=clipped_points[col_name], 
        cmap=cmap, norm=norm,
        s=18, marker="o", edgecolors="none", zorder=2, alpha=0.9
    )

    # C) Overlay Shapefile Boundaries
    boundary_gdf.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=2.5, zorder=3)
    boundary_gdf.plot(ax=ax, facecolor="none", edgecolor="white", linewidth=1.5, zorder=4)

    # D) Add Dynamically Generated Labels with CLEAN WHITE HALO (No Boxes)
    for idx, row in boundary_gdf.iterrows():
        s_label = row[label_col]
        centroid = row.geometry.representative_point()
        
        ax.text(centroid.x, centroid.y, s_label, 
                fontsize=label_fontsize, weight='bold', color='black',
                ha='center', va='center', 
                # This creates a crisp white outline around the text instead of a large blocking box
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")], 
                zorder=5, fontname="Times New Roman")

    # E) Set Extents
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)

    # F) Grid & Ticks
    ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5, alpha=0.5, zorder=6)
    ax.tick_params(axis='both', which='major', labelsize=9, 
                   bottom=True, top=True, left=True, right=True,
                   labelbottom=True, labeltop=True, labelleft=True, labelright=True)
    
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.500))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.500))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

    # G) Scale Bar
    scale_50km = 0.45  
    scale_25km = scale_50km / 2
    x_base = -98.000
    y_base = 28.52
    bar_height = 0.03

    rect1 = mpatches.Rectangle((x_base, y_base), scale_25km, bar_height, edgecolor='black', facecolor='black', zorder=7)
    ax.add_patch(rect1)
    rect2 = mpatches.Rectangle((x_base + scale_25km, y_base), scale_25km, bar_height, edgecolor='black', facecolor='white', zorder=7)
    ax.add_patch(rect2)

    label_y = y_base + bar_height * 1.3
    ax.text(x_base, label_y, "0", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=8, fontname="Times New Roman")
    ax.text(x_base + scale_25km, label_y, "25", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=8, fontname="Times New Roman")
    ax.text(x_base + scale_50km, label_y, "50 km", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=8, fontname="Times New Roman")

    # H) North Arrow
    x_arrow = -96.95
    y_arrow = 30.45
    ax.annotate('', xy=(x_arrow, y_arrow), xytext=(x_arrow, y_arrow - 0.08),
                arrowprops=dict(arrowstyle="->", lw=2, color='black'), zorder=8)
    ax.text(x_arrow, y_arrow - 0.11, "N", ha='center', va='center', 
            color='black', weight='bold', fontsize=14, zorder=8, fontname="Times New Roman")

    # I) Colorbar
    cbar = plt.colorbar(sc, ax=ax, boundaries=bounds, shrink=0.75, pad=0.08)
    cbar.set_label(f"{duration_lbl} PMP for Guadalupe River Basin", weight='bold', fontsize=11, fontname="Times New Roman")

    # J) Titles & Labels (Updated to Watershedwise/Subwatershedwise)
    plt.title(f"{duration_lbl} Probable Maximum Precipitation (PMP) for Guadalupe River Basin\n({boundary_type})", 
              fontsize=16, weight='bold', pad=15, fontname="Times New Roman")
              
    ax.set_xlabel("Longitude", fontsize=11, fontname="Times New Roman")
    ax.set_ylabel("Latitude", fontsize=11, fontname="Times New Roman")
    ax.set_aspect("equal")

    # K) Save
    output_file = os.path.join(out_dir, f"{duration_lbl}_PMP_guadalupe_{boundary_type.replace(' ', '_')}.png")
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()


# ==========================================================
# 4. RUN THE GENERATION
# ==========================================================

print("\nGenerating WATERSHED maps (Clipped + Clean Text Halo)...")
for col in pmp_columns:
    dur_label = duration_map.get(col, col)
    print(f" -> Processing {dur_label} Watershedwise Map...")
    # Using title "Watershedwise" and slightly larger font (10) for main watersheds
    generate_pmp_map(col, dur_label, ws_gdf, "Watershedwise", OUTPUT_DIR_WS, "main_id", 10)

print("\nGenerating SUBWATERSHED maps (Clipped + Clean Text Halo)...")
for col in pmp_columns:
    dur_label = duration_map.get(col, col)
    print(f" -> Processing {dur_label} Subwatershedwise Map...")
    # Using title "Subwatershedwise" and a smaller font (6) for the dense subwatersheds
    generate_pmp_map(col, dur_label, subws_gdf, "Subwatershedwise", OUTPUT_DIR_SUBWS, "final_id", 6)

print("\nSuccess! Maps created with clean, readable labels and updated titles.")