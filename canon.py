import os
import sys
import gc
import logging
import warnings

# Configure production-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Catch and suppress non-critical warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Graceful dependency checking
try:
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import calculate_default_transform, Resampling
    from affine import Affine
    import whitebox
    import numpy as np
    from tqdm import tqdm
    from pyproj import CRS
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_utm_crs_info
except ImportError as e:
    logger.error(f"Missing required package: {e.name}")
    logger.error("Please install dependencies: pip install rasterio numpy whitebox tqdm pyproj affine")
    sys.exit(1)


def get_local_utm_crs(lon: float, lat: float) -> CRS:
    """Dynamically determines the appropriate UTM projection for a given Lat/Lon."""
    utm_crs_list = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=AreaOfInterest(
            west_lon_degree=lon, south_lat_degree=lat,
            east_lon_degree=lon, north_lat_degree=lat
        ),
    )
    if not utm_crs_list:
        raise ValueError(f"Could not determine UTM CRS for coordinate: ({lon}, {lat})")
    return CRS.from_epsg(utm_crs_list[0].code)


def reproject_out_of_core(input_path: str, tmp_proj_path: str) -> str:
    """
    Reprojects the DEM to UTM in chunks. Includes a safety downsampler 
    to ensure the resulting array will fit in standard laptop RAM 
    during global hydrologic operations.
    """
    # Safe limit for standard laptops: ~150 million pixels (~600MB array)
    # This prevents the 6GB allocation crash you experienced.
    MAX_PIXELS = 150_000_000 

    with rasterio.open(input_path) as src:
        # 1. Determine Target CRS
        if not src.crs.is_geographic:
            logger.info(f"DEM is already projected ({src.crs}).")
            dst_crs = src.crs
        else:
            logger.info(f"DEM is geographic ({src.crs}). Reprojecting to UTM (meters)...")
            center_lon, center_lat = src.lnglat()
            dst_crs = get_local_utm_crs(center_lon, center_lat)
            logger.info(f"Target UTM CRS: {dst_crs.to_string()}")

        # 2. Calculate Default Transform
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        
        # 3. Memory Safety Check (The Fix)
        total_pixels = width * height
        if total_pixels > MAX_PIXELS:
            scale_factor = (total_pixels / MAX_PIXELS) ** 0.5
            new_width = int(width / scale_factor)
            new_height = int(height / scale_factor)
            
            logger.warning(f"DEM footprint ({total_pixels} pixels) exceeds laptop RAM limits.")
            logger.info(f"Downsampling resolution by a factor of {scale_factor:.2f}x to fit in memory...")
            
            # Scale the spatial transform to match the new resolution
            transform = transform * Affine.scale(scale_factor, scale_factor)
            width, height = new_width, new_height

        kwargs = src.meta.copy()
        kwargs.update({
            'crs': dst_crs, 'transform': transform, 'width': width, 'height': height,
            'tiled': True, 'blockxsize': 256, 'blockysize': 256, 'compress': 'lzw'
        })
        
        # 4. Stream the reprojection window-by-window directly to disk
        with WarpedVRT(src, crs=dst_crs, transform=transform, width=width, height=height, resampling=Resampling.bilinear) as vrt:
            with rasterio.open(tmp_proj_path, 'w', **kwargs) as dst:
                for _, window in tqdm(dst.block_windows(1), desc="Reprojecting & Scaling", leave=False):
                    dst.write(vrt.read(1, window=window), 1, window=window)
                    
        logger.info("Reprojection and scaling complete.")
        return tmp_proj_path


def format_final_output(input_path: str, output_path: str, desc: str):
    """
    Reads an uncompressed TIF and writes it to the final destination as a 
    tiled, LZW-compressed GeoTIFF in memory-safe chunks.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Expected intermediate file missing: {input_path}")

    with rasterio.open(input_path) as src:
        meta = src.meta.copy()
        meta.update({
            'driver': 'GTiff',
            'tiled': True,
            'blockxsize': 256,
            'blockysize': 256,
            'compress': 'lzw'
        })
        
        with rasterio.open(output_path, 'w', **meta) as dst:
            for _, window in tqdm(dst.block_windows(1), desc=desc, leave=False):
                dst.write(src.read(1, window=window), 1, window=window)


def run_hydrologic_pipeline(input_dem: str, out_dir: str):
    """Executes hydrologic preprocessing strictly producing 3 files."""
    if not os.path.exists(input_dem):
        raise FileNotFoundError(f"Input DEM not found: {input_dem}")
        
    os.makedirs(out_dir, exist_ok=True)
    
    # Final exact output paths
    out_filled = os.path.join(out_dir, "filled_dem.tif")
    out_fdir = os.path.join(out_dir, "flow_direction.tif")
    out_facc = os.path.join(out_dir, "flow_accumulation.tif")
    
    # Explicit temporary paths inside the output directory
    tmp_proj = os.path.join(out_dir, "tmp_projected.tif")
    tmp_filled = os.path.join(out_dir, "tmp_filled.tif")
    tmp_fdir = os.path.join(out_dir, "tmp_fdir.tif")
    tmp_facc = os.path.join(out_dir, "tmp_facc.tif")

    try:
        # Step 1: Out-of-core Reprojection & RAM-Safe Downsampling
        working_dem_path = reproject_out_of_core(input_dem, tmp_proj)
        
        # Initialize WhiteboxTools instance
        wbt = whitebox.WhiteboxTools()
        wbt.set_verbose_mode(False) # Turn off console spam now that we know it works
        logger.info("Initializing WhiteboxTools...")

        # Step 2: Hydrologic Conditioning
        logger.info("Filling depressions and resolving flats...")
        if wbt.fill_depressions(working_dem_path, tmp_filled) != 0:
            raise RuntimeError("WhiteboxTools failed to fill depressions.")
        
        # Format and save final Filled DEM
        format_final_output(tmp_filled, out_filled, "Compressing Filled DEM")

        # Step 3: Flow Direction
        logger.info("Computing D8 Flow Direction...")
        if wbt.d8_pointer(tmp_filled, tmp_fdir) != 0:
            raise RuntimeError("WhiteboxTools failed to compute flow direction.")
            
        # Format and save final Flow Direction
        format_final_output(tmp_fdir, out_fdir, "Compressing Flow Dir")

        # Step 4: Flow Accumulation
        logger.info("Computing D8 Flow Accumulation...")
        if wbt.d8_flow_accumulation(tmp_filled, tmp_facc) != 0:
            raise RuntimeError("WhiteboxTools failed to compute flow accumulation.")
            
        # Format and save final Flow Accumulation
        format_final_output(tmp_facc, out_facc, "Compressing Flow Acc")
        
        logger.info("Hydrologic preprocessing completed successfully!")

    except Exception as e:
        logger.error(f"An error occurred during processing: {e}")
        raise

    finally:
        # Step 5: Clean up the uncompressed intermediate files
        logger.info("Cleaning up uncompressed intermediate files...")
        for temp_file in [tmp_proj, tmp_filled, tmp_fdir, tmp_facc]:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception as cleanup_error:
                    logger.warning(f"Could not remove {temp_file}: {cleanup_error}")
        
        gc.collect()


if __name__ == "__main__":
    # Defined Paths
    INPUT_DEM_PATH = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\canyon_dem_merged.tif"
    OUTPUT_DIRECTORY = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python"
    
    run_hydrologic_pipeline(INPUT_DEM_PATH, OUTPUT_DIRECTORY)