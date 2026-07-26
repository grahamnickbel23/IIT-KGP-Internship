import math
import urllib.request
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.colors import ListedColormap
from PIL import Image

# ==========================
# INPUT FILES
# ==========================

LULC_FILE = "Guadalupe_LULC_Final.tif"
SOIL_FILE = "Guadalupe_Soil_Aligned.tif"

# ==========================
# Output FILES
# ==========================

CN_TIF = "Guadalupe_CN.tif"
CN_PNG = "Guadalupe_CN_Map_789.png"


# ==========================
# 1. READ DATA & CALCULATE CN
# ==========================
print("=" * 60)
print(" ⚙️ CALCULATING CURVE NUMBERS")
print("=" * 60)

with rasterio.open(LULC_FILE) as src:
    lulc = src.read(1)
    profile = src.profile
    crs = src.crs

with rasterio.open(SOIL_FILE) as src:
    soil = src.read(1)

# Lookup Table (Truncated for brevity, assuming your full table goes here)
CN_TABLE = {
    (41, 201234): 30, (42, 201234): 30, (43, 201234): 35,
    (41, 301234): 55, (42, 301234): 55, (43, 301234): 60,
    (41, 101234): 70, (42, 101234): 70, (43, 101234): 75,
    (52, 201234): 49, (71, 201234): 49, (52, 301234): 69,
    (71, 301234): 69, (52, 101234): 79, (71, 101234): 79,
    (81, 201234): 67, (82, 201234): 72, (81, 301234): 78,
    (82, 301234): 81, (81, 101234): 85, (82, 101234): 88,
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
# 2. PREPARE VISUALIZATION & STATS
# ==========================
print("\n" + "=" * 60)
print(" 🔍 EXTRACTING STATS & DOWNLOADING BASEMAP")
print("=" * 60)

# Calculate Percentages
valid_pixels = np.sum(cn > 0)
p1 = np.sum((cn >= 30) & (cn < 50)) / valid_pixels * 100 if valid_pixels > 0 else 0
p2 = np.sum((cn >= 50) & (cn < 70)) / valid_pixels * 100 if valid_pixels > 0 else 0
p3 = np.sum((cn >= 70) & (cn < 80)) / valid_pixels * 100 if valid_pixels > 0 else 0
p4 = np.sum((cn >= 80) & (cn < 90)) / valid_pixels * 100 if valid_pixels > 0 else 0
p5 = np.sum((cn >= 90)) / valid_pixels * 100 if valid_pixels > 0 else 0

print(f"CN 30-50: {p1:.2f}%")
print(f"CN 50-70: {p2:.2f}%")
print(f"CN 70-80: {p3:.2f}%")
print(f"CN 80-90: {p4:.2f}%")
print(f"CN 90-100: {p5:.2f}%")

# Reclassify for plotting (0 = transparent)
visual_map = np.zeros_like(cn, dtype=np.uint8)
visual_map[(cn >= 30) & (cn < 50)] = 1
visual_map[(cn >= 50) & (cn < 70)] = 2
visual_map[(cn >= 70) & (cn < 80)] = 3
visual_map[(cn >= 80) & (cn < 90)] = 4
visual_map[(cn >= 90)] = 5

# Get bounds and convert to Lat/Lon
bounds = profile['transform'] * (0, 0) + profile['transform'] * (profile['width'], profile['height'])
bounds_obj = rasterio.coords.BoundingBox(bounds[0], bounds[3], bounds[2], bounds[1])
lon_min, lat_min, lon_max, lat_max = transform_bounds(crs, "EPSG:4326", bounds_obj.left, bounds_obj.bottom, bounds_obj.right, bounds_obj.top)

# Tile Helper Functions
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

# Fetch Base Map Tiles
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
# 3. PLOTTING THE MAP
# ==========================
# Define Colors (Added 'dd' hex suffix for background transparency)
colors = [
    "#00000000",  # 0: Transparent background
    "#2166acdd",  # 1: Low (Blue)
    "#1a9850dd",  # 2: Mod (Green)
    "#fee08bdd",  # 3: Elev (Yellow)
    "#f46d43dd",  # 4: High (Orange)
    "#a50026dd"   # 5: Very High (Red)
]
cmap = ListedColormap(colors)

fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')

# Add Basemap and Raster
ax.imshow(np.array(stitched_img), extent=bg_extent, origin="upper", zorder=1)
extent_raster = [lon_min, lon_max, lat_min, lat_max]
ax.imshow(visual_map, cmap=cmap, extent=extent_raster, origin="upper", vmin=0, vmax=5, zorder=2)

# Set exact bounds
ax.set_xlim(-99.80, -96.70)
ax.set_ylim(28.40, 30.60)

# Coordinate Grid
ax.grid(True, which='both', color='gray', linestyle='--', linewidth=0.5, alpha=0.5, zorder=3)
ax.tick_params(axis='both', which='major', labelsize=9, 
               bottom=True, top=True, left=True, right=True,
               labelbottom=True, labeltop=True, labelleft=True, labelright=True)

ax.xaxis.set_major_locator(ticker.MultipleLocator(0.500))
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.500))
ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

# GIS Scale Bar
scale_50km = 0.45  
scale_25km = scale_50km / 2
x_base = -98.000
y_base = 28.52
bar_height = 0.03

ax.add_patch(mpatches.Rectangle((x_base, y_base), scale_25km, bar_height, edgecolor='black', facecolor='black', zorder=5))
ax.add_patch(mpatches.Rectangle((x_base + scale_25km, y_base), scale_25km, bar_height, edgecolor='black', facecolor='white', zorder=5))

label_y = y_base + bar_height * 1.3
ax.text(x_base, label_y, "0", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)
ax.text(x_base + scale_25km, label_y, "25", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)
ax.text(x_base + scale_50km, label_y, "50 km", ha='center', va='bottom', color='black', weight='bold', fontsize=9, zorder=6)

# GIS North Arrow
x_arrow = -96.95
y_arrow = 30.45
ax.annotate('', xy=(x_arrow, y_arrow), xytext=(x_arrow, y_arrow - 0.08),
            arrowprops=dict(arrowstyle="->", lw=2, color='black'), zorder=6)
ax.text(x_arrow, y_arrow - 0.11, "N", ha='center', va='center', 
        color='black', fontname="Times New Roman", weight='bold', fontsize=14, zorder=6)

# Legend
labels = [
    f"CN 30-50 ({p1:.2f}%)",
    f"CN 50-70 ({p2:.2f}%)",
    f"CN 70-80 ({p3:.2f}%)",
    f"CN 80-90 ({p4:.2f}%)",
    f"CN 90-100 ({p5:.2f}%)"
]
patches = [mpatches.Patch(color=colors[i], label=labels[i-1]) for i in range(1, 6)]
legend = ax.legend(handles=patches, title="Curve Number (CN)", title_fontsize=11, loc="lower left", fontsize=10, framealpha=0.9, facecolor='white')
legend.set_zorder(10)

# Title & Export
plt.title("Guadalupe River Basin Curve Number Map", fontname="Times New Roman", fontsize=16, weight='bold', pad=25)
plt.savefig(CN_PNG, dpi=300, bbox_inches="tight")

print(f"\n✅ Success! Complete map saved directly to your folder as: {CN_PNG}")
plt.show()