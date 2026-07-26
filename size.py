import os
import logging
import rasterio
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def calculate_watershed_area(raster_path: str) -> None:
    if not os.path.exists(raster_path):
        raise FileNotFoundError(f"Missing watershed raster: {raster_path}")
        
    with rasterio.open(raster_path) as src:
        logger.info(f"Opening raster: {os.path.basename(raster_path)}")
        logger.info(f"Raster Native CRS: {src.crs}")
        
        # 1. Read the watershed mask (1 = inside watershed, 0/nodata = outside)
        data = src.read(1)
        nodata_val = src.nodata
        
        # 2. Count only the pixels that belong to the watershed
        # We handle potential NoData value variations safely
        if nodata_val is not None:
            if np.isnan(nodata_val):
                valid_mask = (data == 1) & (~np.isnan(data))
            else:
                valid_mask = (data == 1) & (data != nodata_val)
        else:
            valid_mask = (data == 1)
            
        pixel_count = np.sum(valid_mask)
        
        # 3. Calculate the area of a single pixel using the geometric transform resolution
        pixel_width = abs(src.transform.a)
        pixel_height = abs(src.transform.e)
        pixel_area_sq_meters = pixel_width * pixel_height
        
        # 4. Compute total areas
        total_area_sq_meters = pixel_count * pixel_area_sq_meters
        
        # Mathematical conversions:
        # 1 square mile = 2,589,988.11 square meters
        total_area_sq_miles = total_area_sq_meters / 2_589_988.110336
        
        # 5. Display the final production results
        print("\n" + "="*50)
        print("          WATERSHED AREA CALCULATION          ")
        print("="*50)
        print(f"Total Basin Pixels : {pixel_count:,}")
        print(f"Pixel Resolution   : {pixel_width:.2f}m x {pixel_height:.2f}m")
        print(f"Single Pixel Area  : {pixel_area_sq_meters:.2f} m²")
        print("-"*50)
        print(f"Total Area (Meters): {total_area_sq_meters:,.2f} m²")
        print(f"Total Area (Miles) : {total_area_sq_miles:,.2f} mi²")
        print("="*50 + "\n")

if __name__ == "__main__":
    DIR = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python"
    INPUT_RASTER = os.path.join(DIR, "canyon_watershed.tif")
    
    calculate_watershed_area(INPUT_RASTER)