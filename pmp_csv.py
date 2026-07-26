import os
import pandas as pd
import geopandas as gpd
import logging
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress minor spatial warnings
warnings.filterwarnings("ignore")

def clip_csv_to_watershed(csv_path: str, shp_path: str, out_csv_path: str, lon_col: str, lat_col: str) -> None:
    """
    Reads a CSV of spatial points, clips them strictly to the boundary of a 
    provided shapefile polygon, and exports the filtered data to a new CSV.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing CSV file: {csv_path}")
    if not os.path.exists(shp_path):
        raise FileNotFoundError(f"Missing Shapefile: {shp_path}")

    logger.info("Step 1: Loading the Canyon Watershed boundary...")
    watershed_gdf = gpd.read_file(shp_path)
    watershed_crs = watershed_gdf.crs
    logger.info(f"Watershed CRS detected as: {watershed_crs}")

    logger.info("Step 2: Loading the massive PMP CSV data...")
    df = pd.read_csv(csv_path)
    initial_row_count = len(df)
    logger.info(f"Loaded {initial_row_count:,} data points from the original CSV.")

    # Verify the column names exist (case-sensitive)
    if lon_col not in df.columns or lat_col not in df.columns:
        raise KeyError(f"Could not find columns '{lon_col}' or '{lat_col}' in the CSV. Please check the exact spelling and capitalization.")

    logger.info("Step 3: Converting CSV text into spatial geometries...")
    points_gdf = gpd.GeoDataFrame(
        df, 
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs="EPSG:4326" 
    )

    logger.info("Step 4: Aligning coordinate systems...")
    if points_gdf.crs != watershed_crs:
        logger.info(f"Reprojecting points from {points_gdf.crs} to {watershed_crs} to match the watershed...")
        points_gdf = points_gdf.to_crs(watershed_crs)

    logger.info("Step 5: Performing the Spatial Clip (Cookie Cutter)...")
    clipped_points = gpd.clip(points_gdf, watershed_gdf)
    
    final_row_count = len(clipped_points)
    logger.info(f"Clipping complete! Retained {final_row_count:,} points inside the watershed.")
    
    if final_row_count == 0:
        logger.warning("Zero points were found inside the watershed! Check your coordinate columns or projection.")
        return

    logger.info("Step 6: Saving the new, clipped dataset...")
    df_out = pd.DataFrame(clipped_points.drop(columns='geometry'))
    df_out.to_csv(out_csv_path, index=False)
    
    logger.info(f"Success! Clipped data saved to: {out_csv_path}")


if __name__ == "__main__":
    # ---------------------------------------------------------
    # EXACT FILE PATHS
    # ---------------------------------------------------------
    DIR = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python"
    
    INPUT_CSV = os.path.join(DIR, "General storm_PMP.csv")
    INPUT_SHAPEFILE = os.path.join(DIR, "canyon_watershed.shp")
    OUTPUT_CSV = os.path.join(DIR, "canyon_pmp_clipped.csv")
    
    # ---------------------------------------------------------
    # UPDATED COLUMN NAMES (Matched exactly to your CSV)
    # ---------------------------------------------------------
    LONGITUDE_COLUMN = "POINT_X"  
    LATITUDE_COLUMN = "POINT_Y"   
    
    clip_csv_to_watershed(INPUT_CSV, INPUT_SHAPEFILE, OUTPUT_CSV, LONGITUDE_COLUMN, LATITUDE_COLUMN)