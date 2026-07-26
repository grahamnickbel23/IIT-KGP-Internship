import os
import sys
import gc
import json
import logging
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import Window
import whitebox
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_complete_delineation(streams_path: str, fdir_path: str, out_dir: str, lon: float, lat: float) -> None:
    # 1. Setup exact file paths
    out_geojson = os.path.join(out_dir, "snapped_outlet.geojson")
    tmp_pour_point = os.path.join(out_dir, "tmp_pourpoint.tif")
    tmp_watershed = os.path.join(out_dir, "tmp_watershed.tif")
    out_watershed = os.path.join(out_dir, "canyon_watershed.tif")

    try:
        # Step A: Snap user coordinates onto the core network highway
        logger.info(f"Step A: Snapping coordinates (Lon: {lon}, Lat: {lat}) to stream network...")
        with rasterio.open(streams_path) as src:
            transformer_to_raster = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            transformer_to_wgs84 = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            
            dam_x, dam_y = transformer_to_raster.transform(lon, lat)
            col_float, row_float = ~src.transform * (dam_x, dam_y)
            col, row = int(col_float), int(row_float)
            
            # Safe localized window chunking (3km bounding radius)
            radius_pixels = int(3000.0 / abs(src.transform.a))
            row_start, row_end = max(0, row - radius_pixels), min(src.height, row + radius_pixels)
            col_start, col_end = max(0, col - radius_pixels), min(src.width, col + radius_pixels)
            
            window = Window.from_slices((row_start, row_end), (col_start, col_end))
            chunk = src.read(1, window=window)
            stream_coords = np.argwhere(chunk == 1)
            
            if len(stream_coords) == 0:
                raise ValueError("No streams found within search buffer zone.")
                
            distances = np.sqrt((stream_coords[:, 0] - (row - row_start))**2 + (stream_coords[:, 1] - (col - col_start))**2)
            min_idx = np.argmin(distances)
            
            snap_r = stream_coords[min_idx][0] + row_start
            snap_c = stream_coords[min_idx][1] + col_start
            
            snap_x, snap_y = src.transform * (snap_c, snap_r)
            snap_lon, snap_lat = transformer_to_wgs84.transform(snap_x, snap_y)
            
            with open(out_geojson, 'w') as f:
                json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [snap_lon, snap_lat]}, "properties": {"name": "Canyon Dam Snapped"}}]}, f, indent=4)
            logger.info("Coordinates successfully snapped onto main stream line.")

        # Step B: Burn the corrected outlet coordinate point into a structural raster mask
        logger.info("Step B: Rasterizing the pour point block...")
        with rasterio.open(fdir_path) as src:
            col_f, row_f = ~src.transform * (snap_x, snap_y)
            target_col, target_row = int(col_f), int(row_f)
            
            meta = src.meta.copy()
            meta.update({'dtype': rasterio.uint8, 'nodata': 0, 'compress': 'lzw', 'tiled': True, 'blockxsize': 256, 'blockysize': 256})
            
            with rasterio.open(tmp_pour_point, 'w', **meta) as dst:
                for _, win in dst.block_windows(1):
                    block = np.zeros((win.height, win.width), dtype=np.uint8)
                    if (win.row_off <= target_row < win.row_off + win.height) and (win.col_off <= target_col < win.col_off + win.width):
                        block[target_row - win.row_off, target_col - win.col_off] = 1
                    dst.write(block, 1, window=win)

        # Step C: Trace all upstream pathways using WhiteboxTools
        logger.info("Step C: Tracing watershed upstream (Disk-based calculation)...")
        wbt = whitebox.WhiteboxTools()
        wbt.set_verbose_mode(False)
        if wbt.watershed(fdir_path, tmp_pour_point, tmp_watershed) != 0:
            raise RuntimeError("WhiteboxTools processing engine hit an internal execution error.")

        # Step D: Save output as an LZW compressed GeoTIFF
        logger.info("Step D: Compressing output format to canyon_watershed.tif...")
        with rasterio.open(tmp_watershed) as src:
            meta = src.meta.copy()
            meta.update({'driver': 'GTiff', 'tiled': True, 'blockxsize': 256, 'blockysize': 256, 'compress': 'lzw'})
            with rasterio.open(out_watershed, 'w', **meta) as dst:
                for _, win in dst.block_windows(1):
                    dst.write(src.read(1, window=win), 1, window=win)
                    
        logger.info("Success! Your full watershed raster map is ready.")

    except Exception as e:
        logger.error(f"Process pipeline failed: {e}")
        raise
    finally:
        # Clean up uncompressed working cache files
        for f in [tmp_pour_point, tmp_watershed]:
            if os.path.exists(f):
                os.remove(f)
        gc.collect()

if __name__ == "__main__":
    DIR = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python"
    
    run_complete_delineation(
        streams_path=os.path.join(DIR, "streams.tif"),
        fdir_path=os.path.join(DIR, "flow_direction.tif"),
        out_dir=DIR,
        lon=-98.19666,  # Your clean Coordinate Capture click
        lat=29.86381
    )