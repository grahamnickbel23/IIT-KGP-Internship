import os
import string
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# ==========================================================
# INPUT PATHS 
# ==========================================================
INPUT_CSV = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\pmp\General storm_PMP.csv"
WATERSHED_SHP = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Watersheds\Watersheds.shp"
SUBWATERSHED_SHP = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\curve_no\Subwatersheds\Subwatersheds.shp"

# ==========================================================
# OUTPUT DIRECTORIES (Creates exactly what you requested)
# ==========================================================
OUTPUT_DIR_WS = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\pmp\watershed_csv"
OUTPUT_DIR_SUBWS = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\pmp\subwatershed_csv"

os.makedirs(OUTPUT_DIR_WS, exist_ok=True)
os.makedirs(OUTPUT_DIR_SUBWS, exist_ok=True)

# Map all 12 columns from your Excel file to their respective hours
duration_map = {
    "PMP_01": "1", "PMP_02": "2", "PMP_03": "3",
    "PMP_04": "4", "PMP_05": "5", "PMP_06": "6",
    "PMP_12": "12", "PMP_24": "24", "PMP_48": "48",
    "PMP_72": "72", "PMP_96": "96", "PMP_120": "120"
}

def get_alpha_suffix(n):
    """Converts 0 -> A, 1 -> B, ..., 26 -> AA"""
    if n < 26:
        return string.ascii_uppercase[n]
    else:
        return string.ascii_uppercase[n // 26 - 1] + string.ascii_uppercase[n % 26]

# ==========================================================
# 1. LOAD DATA & ASSIGN IDS (W1, W1A...)
# ==========================================================
print("Loading PMP CSV and converting to spatial points...")
df = pd.read_csv(INPUT_CSV)
pmp_columns = [c for c in df.columns if c in duration_map.keys()]

# Create Spatial Points
geometry = [Point(xy) for xy in zip(df['POINT_X'], df['POINT_Y'])]
points_gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

print("Processing Shapefiles (West-to-East order)...")

# Watersheds Processing
ws_gdf = gpd.read_file(WATERSHED_SHP).to_crs("EPSG:4326")
ws_gdf['centroid_x'] = ws_gdf.geometry.centroid.x
ws_gdf = ws_gdf.sort_values(by='centroid_x').reset_index(drop=True)
ws_gdf['main_id'] = ["W" + str(i + 1) for i in range(len(ws_gdf))]

# Subwatersheds Processing
subws_gdf = gpd.read_file(SUBWATERSHED_SHP).to_crs("EPSG:4326")
subws_gdf['sub_x'] = subws_gdf.geometry.centroid.x

# Link subwatersheds to parent watershed
sub_centroids = subws_gdf.copy()
sub_centroids.geometry = sub_centroids.geometry.centroid
joined = gpd.sjoin(sub_centroids, ws_gdf[['main_id', 'geometry']], how='left', predicate='intersects')
joined = joined[~joined.index.duplicated(keep='first')]
subws_gdf['main_id'] = joined['main_id']

# Assign Subwatershed IDs (W1A, W1B...)
subws_gdf['final_id'] = "Unk"
for main_id, group in subws_gdf.groupby('main_id', dropna=False):
    group = group.sort_values(by='sub_x')
    for i, idx in enumerate(group.index):
        if pd.isna(main_id):
            subws_gdf.at[idx, 'final_id'] = f"U{i+1}"
        else:
            subws_gdf.at[idx, 'final_id'] = f"{main_id}{get_alpha_suffix(i)}"

# ==========================================================
# 2. CALCULATE AVERAGES FOR WATERSHEDS
# ==========================================================
print("\nCalculating spatial averages for Main Watersheds...")
pts_in_ws = gpd.sjoin(points_gdf, ws_gdf[['main_id', 'geometry']], how='inner', predicate='intersects')

for col in pmp_columns:
    hour = duration_map[col]
    
    # Calculate Mean
    ws_mean_df = pts_in_ws.groupby('main_id')[col].mean().reset_index()
    
    # Rename columns to exactly what you requested
    ws_mean_df.columns = ["sheds", "average"]
    
    # Sort correctly (W1, W2 ... W10)
    ws_mean_df['sort_key'] = ws_mean_df['sheds'].str.extract(r'(\d+)').astype(int)
    ws_mean_df = ws_mean_df.sort_values('sort_key').drop(columns=['sort_key'])
    
    # Round to 3 decimal places
    ws_mean_df["average"] = ws_mean_df["average"].round(3)
    
    # Save to CSV (e.g., 1_hour_csv.csv)
    out_file = os.path.join(OUTPUT_DIR_WS, f"{hour}_hour_csv.csv")
    ws_mean_df.to_csv(out_file, index=False)

# ==========================================================
# 3. CALCULATE AVERAGES FOR SUBWATERSHEDS
# ==========================================================
print("Calculating spatial averages for Subwatersheds...")
pts_in_subws = gpd.sjoin(points_gdf, subws_gdf[['final_id', 'main_id', 'geometry']], how='inner', predicate='intersects')

for col in pmp_columns:
    hour = duration_map[col]
    
    # Calculate Mean
    subws_mean_df = pts_in_subws.groupby(['final_id', 'main_id'])[col].mean().reset_index()
    
    # Drop parent id and rename columns to exactly what you requested
    subws_mean_df = subws_mean_df[['final_id', col]]
    subws_mean_df.columns = ["sheds", "average"]
    
    # Sort correctly (W1A, W1B ... W10A)
    subws_mean_df['num_key'] = subws_mean_df['sheds'].str.extract(r'(\d+)').astype(int)
    subws_mean_df = subws_mean_df.sort_values(['num_key', 'sheds']).drop(columns=['num_key'])
    
    # Round to 3 decimal places
    subws_mean_df["average"] = subws_mean_df["average"].round(3)
    
    # Save to CSV (e.g., 1_hour_csv.csv)
    out_file = os.path.join(OUTPUT_DIR_SUBWS, f"{hour}_hour_csv.csv")
    subws_mean_df.to_csv(out_file, index=False)

print(f"\nSuccess! 12 Watershed CSVs saved to:\n{OUTPUT_DIR_WS}")
print(f"Success! 12 Subwatershed CSVs saved to:\n{OUTPUT_DIR_SUBWS}")