import os
import math
import string
import urllib.request
import numpy as np
import rasterio
import geopandas as gpd
import pandas as pd
from rasterio.warp import transform_bounds, calculate_default_transform, reproject, Resampling
from rasterio.mask import mask
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from PIL import Image

# Force ALL map text to Times New Roman globally
plt.rcParams['font.family'] = 'Times New Roman'

# Ensures GeoPandas handles index files safely
os.environ["SHAPE_RESTORE_SHX"] = "YES"

# ==========================
# FILE PATHS
# ==========================
CN_TIF = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Guadalupe_CN.tif"

# We need BOTH shapefiles now to create the parent-child labels (W1 -> W1A)
MAIN_SHAPEFILE = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Watersheds\Watersheds.shp"
SUB_SHAPEFILE = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Subwatersheds\Subwatersheds.shp"

# Output Files
OUTPUT_MAP_PNG = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Guadalupe_Curve_no_Subwatershed.png"
OUTPUT_CSV = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Guadalupe_Curve_no_Subwatershed.csv"

# ==========================
# HELPER FUNCTIONS (OSM TILES)
# ==========================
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

# ==========================
# PART 1: PARENT-CHILD LABELING LOGIC
# ==========================
print("Loading Shapefiles and computing Parent-Child labels (W1 -> W1A)...")

with rasterio.open(CN_TIF) as src:
    target_crs = src.crs

    # 1. Load and sort Main Watersheds (W1, W2...)
    main_gdf = gpd.read_file(MAIN_SHAPEFILE).to_crs(target_crs)
    main_gdf['centroid_x'] = main_gdf.geometry.centroid.x
    main_gdf = main_gdf.sort_values(by='centroid_x').reset_index(drop=True)
    main_gdf['main_id'] = ["W" + str(i + 1) for i in range(len(main_gdf))]

    # 2. Load Subwatersheds
    sub_gdf = gpd.read_file(SUB_SHAPEFILE).to_crs(target_crs)
    sub_gdf['sub_x'] = sub_gdf.geometry.centroid.x
    
    # Use centroids of subwatersheds to find which Main Watershed they fall inside
    sub_centroids = sub_gdf.copy()
    sub_centroids.geometry = sub_centroids.geometry.centroid
    
    # Perform Spatial Join
    joined = gpd.sjoin(sub_centroids, main_gdf[['main_id', 'geometry']], how='left', predicate='intersects')
    joined = joined[~joined.index.duplicated(keep='first')] # Remove accidental duplicate border matches
    sub_gdf['main_id'] = joined['main_id']

    # 3. Assign letters (A, B, C...) based on West-to-East order within each Parent Watershed
    sub_gdf['final_id'] = "Unk"
    for main_id, group in sub_gdf.groupby('main_id', dropna=False):
        group = group.sort_values(by='sub_x')
        for i, idx in enumerate(group.index):
            if pd.isna(main_id):
                # Fallback if a subwatershed somehow falls outside the main boundaries
                sub_gdf.at[idx, 'final_id'] = f"U{i+1}"
            else:
                sub_gdf.at[idx, 'final_id'] = f"{main_id}{get_alpha_suffix(i)}"

# ==========================
# PART 2: EXTRACT CN STATS & EXPORT CSV
# ==========================
print("Extracting detailed Curve Number statistics for the CSV...")
csv_data = []

with rasterio.open(CN_TIF) as src:
    for idx, row in sub_gdf.iterrows():
        s_id = row['final_id']
        geom = [row.geometry]
        
        try:
            out_image, _ = mask(src, geom, crop=True)
            valid_pixels = out_image[out_image > 0]
            
            if len(valid_pixels) == 0:
                continue
                
            mean_cn = valid_pixels.mean()
            total_px = len(valid_pixels)
            
            p1 = np.sum((valid_pixels >= 30) & (valid_pixels < 50)) / total_px * 100
            p2 = np.sum((valid_pixels >= 50) & (valid_pixels < 70)) / total_px * 100
            p3 = np.sum((valid_pixels >= 70) & (valid_pixels < 80)) / total_px * 100
            p4 = np.sum((valid_pixels >= 80) & (valid_pixels < 90)) / total_px * 100
            p5 = np.sum(valid_pixels >= 90) / total_px * 100
            
            csv_data.append({
                "Subwatershed ID": s_id,
                "Parent Watershed": row['main_id'] if not pd.isna(row['main_id']) else "Unknown",
                "Mean CN": round(mean_cn, 1),
                "CN 30-50 (%)": round(p1, 1),
                "CN 50-70 (%)": round(p2, 1),
                "CN 70-80 (%)": round(p3, 1),
                "CN 80-90 (%)": round(p4, 1),
                "CN 90-100 (%)": round(p5, 1)
            })
            
        except ValueError:
            pass

df = pd.DataFrame(csv_data)
# Sort final CSV alphabetically by Subwatershed ID so W1A comes before W1B, W2A, etc.
df = df.sort_values(by="Subwatershed ID")
df.to_csv(OUTPUT_CSV, index=False)
print(f"Success! CSV saved with {len(df)} rows at: {OUTPUT_CSV}")

# ==========================
# PART 3: PREPARE RASTER FOR MAP
# ==========================
print("Loading and precisely warping Curve Number data to Lat/Lon...")
with rasterio.open(CN_TIF) as src:
    dst_crs = "EPSG:4326"
    transform, width, height = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
    cn_matrix = np.zeros((height, width), dtype=np.float32)
    reproject(
        source=rasterio.band(src, 1),
        destination=cn_matrix,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest
    )
    lon_min, lat_max = transform[2], transform[5]
    lon_max = transform[2] + transform[0] * width
    lat_min = transform[5] + transform[4] * height

visual_map = np.zeros_like(cn_matrix, dtype=np.uint8)
visual_map[(cn_matrix >= 30) & (cn_matrix < 50)] = 1
visual_map[(cn_matrix >= 50) & (cn_matrix < 70)] = 2
visual_map[(cn_matrix >= 70) & (cn_matrix < 80)] = 3
visual_map[(cn_matrix >= 80) & (cn_matrix < 90)] = 4
visual_map[(cn_matrix >= 90)] = 5

# Reproject Subwatersheds for Matplotlib
sub_gdf = sub_gdf.to_crs("EPSG:4326")

# ==========================
# PART 4: BASEMAP DOWNLOAD
# ==========================
print("Downloading background map layout tiles...")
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

# ==========================
# PART 5: GENERATE MAP WITH LABELS
# ==========================
print("Generating the final Subwatershed map...")
colors = ["#00000000", "#2166acdd", "#1a9850dd", "#fee08bdd", "#f46d43dd", "#a50026dd"]
cmap = plt.cm.colors.ListedColormap(colors)

fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')

ax.imshow(np.array(stitched_img), extent=bg_extent, origin="upper", zorder=1)
extent_raster = [lon_min, lon_max, lat_min, lat_max]
ax.imshow(visual_map, cmap=cmap, extent=extent_raster, origin="upper", vmin=0, vmax=5, zorder=2)

sub_gdf.plot(ax=ax, edgecolor="white", linewidth=0.8, facecolor="none", zorder=3)

# ---- ADDING W1A, W1B LABELS TO THE MAP ----
for idx, row in sub_gdf.iterrows():
    s_label = row['final_id']
    centroid = row.geometry.representative_point()
    # Font size is smaller (8) so the many labels don't crash into each other
    ax.text(centroid.x, centroid.y, s_label, 
            fontsize=8, weight='bold', color='black',
            ha='center', va='center', 
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1), 
            zorder=4, fontname="Times New Roman")
# -----------------------------------------

ax.set_xlim(-99.80, -96.70)
ax.set_ylim(28.40, 30.60)
ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5, alpha=0.5, zorder=4)
ax.tick_params(axis='both', which='major', labelsize=9, bottom=True, top=True, left=True, right=True, labelbottom=True, labeltop=True, labelleft=True, labelright=True)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.500))
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.500))
ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

scale_50km = 0.45  
scale_25km = scale_50km / 2
x_base, y_base, bar_height = -98.000, 28.52, 0.03
ax.add_patch(mpatches.Rectangle((x_base, y_base), scale_25km, bar_height, edgecolor='black', facecolor='black', zorder=5))
ax.add_patch(mpatches.Rectangle((x_base + scale_25km, y_base), scale_25km, bar_height, edgecolor='black', facecolor='white', zorder=5))
label_y = y_base + bar_height * 1.3
ax.text(x_base, label_y, "0", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6, fontname="Times New Roman")
ax.text(x_base + scale_25km, label_y, "25", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6, fontname="Times New Roman")
ax.text(x_base + scale_50km, label_y, "50 km", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6, fontname="Times New Roman")

x_arrow, y_arrow = -96.95, 30.45
ax.annotate('', xy=(x_arrow, y_arrow), xytext=(x_arrow, y_arrow - 0.08), arrowprops=dict(arrowstyle="->", lw=2, color='black'), zorder=6)
ax.text(x_arrow, y_arrow - 0.11, "N", ha='center', va='center', color='black', fontname="Times New Roman", weight='bold', fontsize=14, zorder=6)

# ---- UPDATED LEGEND WITH TITLE ----
labels = ["CN 30-50", "CN 50-70", "CN 70-80", "CN 80-90", "CN 90-100"]
patches = [mpatches.Patch(color=colors[i], label=labels[i-1]) for i in range(1, 6)]
legend = ax.legend(handles=patches, loc="lower left", fontsize=10, framealpha=0.9, facecolor='white', title="Curve Numbers")
legend.get_title().set_fontweight('bold') # Make title bold
legend.get_title().set_fontsize(11)       # Slightly bigger than the items
legend.set_zorder(10)
# -----------------------------------

plt.title("Guadalupe River Basin (Subwatershedwise) Curve Number Map", fontname="Times New Roman", fontsize=16, weight='bold', pad=25)

plt.savefig(OUTPUT_MAP_PNG, dpi=300, bbox_inches="tight")
print(f"Success! Map Image Saved at: {OUTPUT_MAP_PNG}")
plt.show()