import os
import logging
import whitebox

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def raster_to_shapefile(raster_path: str, out_shp_path: str) -> None:
    if not os.path.exists(raster_path):
        raise FileNotFoundError(f"Missing input raster: {raster_path}")
        
    logger.info("Initializing disk-based vectorization engine...")
    wbt = whitebox.WhiteboxTools()
    wbt.set_verbose_mode(False)
    
    logger.info(f"Converting {os.path.basename(raster_path)} to vector polygon...")
    if wbt.raster_to_vector_polygons(raster_path, out_shp_path) != 0:
        raise RuntimeError("The vector polygon conversion failed.")
        
    logger.info(f"Success! Vector shapefile saved to: {out_shp_path}")

if __name__ == "__main__":
    DIR = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python"
    INPUT_RASTER = os.path.join(DIR, "canyon_watershed.tif")
    OUTPUT_SHAPEFILE = os.path.join(DIR, "canyon_watershed.shp")
    
    raster_to_shapefile(INPUT_RASTER, OUTPUT_SHAPEFILE)