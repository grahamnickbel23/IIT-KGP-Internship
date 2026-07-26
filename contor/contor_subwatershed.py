import os
import math
import urllib.request
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.warp import transform_bounds, calculate_default_transform, reproject, Resampling
from scipy.ndimage import gaussian_filter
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
LULC_FILE = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Guadalupe_LULC_Final.tif"
SOIL_FILE = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Guadalupe_Soil_Aligned.tif"
CN_TIF = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Guadalupe_CN.tif"
SHAPEFILE_PATH = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Subwatersheds\Subwatersheds.shp"
OUTPUT_PNG = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\contor\Guadalupe_Curve_no_contor_Subwatershedwise_Final.png"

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

# ==========================
# GENERATE BASE CN RASTER
# ==========================
print("Generating Base Curve Number Raster...")
with rasterio.open(LULC_FILE) as src:
    lulc = src.read(1)
    profile = src.profile

with rasterio.open(SOIL_FILE) as src:
    soil = src.read(1)

CN_TABLE = {
    (41, 201234): 30, (42, 201234): 30, (43, 201234): 35,
    (41, 301234): 55, (42, 301234): 55, (43, 301234): 60,
    (41, 101234): 70, (42, 101234): 70, (43, 101234): 75,
    (52, 201234): 49, (71, 201234): 49,
    (52, 301234): 69, (71, 301234): 69,
    (52, 101234): 79, (71, 101234): 79,
    (81, 201234): 67, (82, 201234): 72,
    (81, 301234): 78, (82, 301234): 81,
    (81, 101234): 85, (82, 101234): 88,
    (21, 201234): 77, (22, 201234): 85, (23, 201234): 90, (24, 201234): 95,
    (21, 301234): 85, (22, 301234): 90, (23, 301234): 94, (24, 301234): 98,
    (21, 101234): 89, (22, 101234): 92, (23, 101234): 96, (24, 101234): 98,
    (31, 201234): 68, (31, 301234): 80, (31, 101234): 88,
    (11, 201234): 100, (11, 301234): 100, (11, 101234): 100,
    (90, 201234): 90, (90, 301234): 93, (90, 101234): 95,
    (95, 201234): 90, (95, 301234): 93, (95, 101234): 95,
}

cn = np.zeros_like(lulc, dtype=np.float32)
for (lulc_code, soil_code), cn_value in CN_TABLE.items():
    mask = ((lulc == lulc_code) & (soil == soil_code))
    cn[mask] = cn_value

invalid = ((soil == 0) | (lulc == 250))
cn[invalid] = 0

profile.update(dtype=rasterio.float32, count=1, nodata=0)
with rasterio.open(CN_TIF, "w", **profile) as dst:
    dst.write(cn.astype(np.float32), 1)

# ==========================
# REPROJECT & SMOOTH RASTER
# ==========================
print("Reprojecting to Lat/Lon and applying contour smoothing...")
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

# Heavy smoothing for clean contour lines
cn_masked = np.where(cn_matrix > 0, cn_matrix, np.nan)
cn_filled = np.where(np.isnan(cn_masked), np.nanmean(cn_masked), cn_masked)
cn_smoothed = gaussian_filter(cn_filled, sigma=20.0)
cn_smoothed = np.where(cn_matrix > 0, cn_smoothed, np.nan) # Re-apply the basin boundaries

# Load Watershed Boundaries and reproject to Lat/Lon
print("Loading Watershed Boundaries...")
watersheds_gdf = gpd.read_file(SHAPEFILE_PATH).to_crs("EPSG:4326")

# ==========================
# BASEMAP DOWNLOAD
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
# GENERATE MAP WITH CONTOURS
# ==========================
print("Generating the final Contour Map Layout...")

fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')

# 1. Plot OpenStreetMap Background
ax.imshow(np.array(stitched_img), extent=bg_extent, origin="upper", zorder=1)

# 2. Draw Contour Map
# FIXED: Starts strictly at 30 with intervals of 5 up to 105
contour_levels = np.arange(30, 105, 5) 
extent_raster = [lon_min, lon_max, lat_min, lat_max]

# Filled colors (alpha=0.85 lets the street map peek through slightly)
contour_fill = ax.contourf(cn_smoothed, levels=contour_levels, cmap='Spectral_r', 
                           extend='max', extent=extent_raster, origin='upper', zorder=2, alpha=0.85)

# Black contour lines (NO LABELS DRAWN ON LINES)
contour_lines = ax.contour(cn_smoothed, levels=contour_levels, colors='black', 
                           linewidths=0.5, alpha=0.6, extent=extent_raster, origin='upper', zorder=3)

# 3. OVERLAY WATERSHED BOUNDARIES (White lines on top of the contours)
watersheds_gdf.plot(ax=ax, edgecolor="white", linewidth=1.5, facecolor="none", zorder=4)

# 4. Axes limits and Grid
ax.set_xlim(-99.80, -96.70)
ax.set_ylim(28.40, 30.60)
ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5, alpha=0.5, zorder=5)

# Explicitly setting fontname for tick labels
ax.tick_params(axis='both', which='major', labelsize=9, bottom=True, top=True, left=True, right=True, labelbottom=True, labeltop=True, labelleft=True, labelright=True)
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontname('Times New Roman')

ax.xaxis.set_major_locator(ticker.MultipleLocator(0.500))
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.500))
ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

# 5. Scale Bar
scale_50km = 0.45  
scale_25km = scale_50km / 2
x_base, y_base, bar_height = -98.000, 28.52, 0.03
ax.add_patch(mpatches.Rectangle((x_base, y_base), scale_25km, bar_height, edgecolor='black', facecolor='black', zorder=6))
ax.add_patch(mpatches.Rectangle((x_base + scale_25km, y_base), scale_25km, bar_height, edgecolor='black', facecolor='white', zorder=6))
label_y = y_base + bar_height * 1.3
ax.text(x_base, label_y, "0", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=7, fontname="Times New Roman")
ax.text(x_base + scale_25km, label_y, "25", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=7, fontname="Times New Roman")
ax.text(x_base + scale_50km, label_y, "50 km", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=7, fontname="Times New Roman")

# 6. North Arrow
x_arrow, y_arrow = -96.95, 30.45
ax.annotate('', xy=(x_arrow, y_arrow), xytext=(x_arrow, y_arrow - 0.08), arrowprops=dict(arrowstyle="->", lw=2, color='black'), zorder=7)
ax.text(x_arrow, y_arrow - 0.11, "N", ha='center', va='center', color='black', fontname="Times New Roman", weight='bold', fontsize=14, zorder=7)

# 7. Colorbar Legend 
# FIXED: Colorbar ticks now also start at 30
cbar = plt.colorbar(contour_fill, shrink=0.7, pad=0.08, ticks=np.arange(30, 105, 5))
cbar.set_label('Curve Number (CN)', fontsize=14, weight='bold', fontname="Times New Roman")
cbar.ax.tick_params(labelsize=10)

# Explicitly force colorbar tick text to Times New Roman
for tick in cbar.ax.get_yticklabels():
    tick.set_fontname("Times New Roman")

# 8. Final Title
plt.title("Guadalupe River Bain (SubWatershedwise) Curve Number Contour Map", fontname="Times New Roman", fontsize=16, weight='bold', pad=25)

plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
print(f"Success! Professional Contour Map Saved at: {OUTPUT_PNG}")
plt.show()