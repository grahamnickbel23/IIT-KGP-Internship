import os
import json
import logging
import gc
import rasterio
import numpy as np
from pyproj import Transformer
from rasterio.windows import Window

# Configure production-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def snap_outlet_to_stream(streams_path: str, out_geojson_path: str, dam_lon: float, dam_lat: float, search_radius_m: float = 2000.0) -> None:
    """
    Snaps a geographic coordinate to the nearest stream pixel within a specified search radius.
    Uses windowed reading to safely query massive rasters without overloading RAM.
    
    Parameters:
        streams_path (str): Path to the binary streams.tif (1 = stream)
        out_geojson_path (str): Path to save the snapped_outlet.geojson
        dam_lon (float): Longitude of the dam (WGS84)
        dam_lat (float): Latitude of the dam (WGS84)
        search_radius_m (float): How far to search for a stream in meters
    """
    if not os.path.exists(streams_path):
        raise FileNotFoundError(f"Input streams file not found: {streams_path}")

    logger.info(f"Target Input Coordinates: Lon {dam_lon}, Lat {dam_lat}")
    logger.info(f"Search Radius: {search_radius_m} meters")

    try:
        with rasterio.open(streams_path) as src:
            raster_crs = src.crs
            transform = src.transform
            
            # 1. Set up coordinate transformers
            # GeoJSON standard requires WGS84 (EPSG:4326), but the raster is in local UTM
            transformer_to_raster = Transformer.from_crs("EPSG:4326", raster_crs, always_xy=True)
            transformer_to_wgs84 = Transformer.from_crs(raster_crs, "EPSG:4326", always_xy=True)
            
            # 2. Project target Lat/Lon into the Raster's UTM space
            dam_x, dam_y = transformer_to_raster.transform(dam_lon, dam_lat)
            
            # 3. Convert UTM coordinates to Raster Row/Col
            col_float, row_float = ~transform * (dam_x, dam_y)
            col, row = int(col_float), int(row_float)
            
            # Verify the point falls within the raster bounds
            if not (0 <= row < src.height and 0 <= col < src.width):
                raise ValueError("The provided coordinates fall outside the bounds of the DEM.")

            # 4. Calculate a safe Window (bounding box) to load into RAM
            # transform.a represents the pixel width in meters
            pixel_size_m = abs(transform.a) 
            radius_pixels = int(search_radius_m / pixel_size_m)
            
            row_start = max(0, row - radius_pixels)
            row_end = min(src.height, row + radius_pixels)
            col_start = max(0, col - radius_pixels)
            col_end = min(src.width, col + radius_pixels)
            
            window = Window.from_slices((row_start, row_end), (col_start, col_end))
            
            logger.info("Reading localized search window into memory...")
            chunk = src.read(1, window=window)
            
            # 5. Find all stream pixels in the chunk
            # np.argwhere returns an array of [row, col] indices relative to the chunk
            stream_coords = np.argwhere(chunk == 1)
            
            if len(stream_coords) == 0:
                raise ValueError(f"No stream pixels found within {search_radius_m}m. Try increasing the search radius.")
                
            # 6. Calculate Euclidean distance from the target to all stream pixels
            # The target's location relative to the top-left of the chunk
            target_r_chunk = row - row_start
            target_c_chunk = col - col_start
            
            distances = np.sqrt((stream_coords[:, 0] - target_r_chunk)**2 + (stream_coords[:, 1] - target_c_chunk)**2)
            
            # 7. Identify the nearest stream pixel
            min_idx = np.argmin(distances)
            snap_r_chunk, snap_c_chunk = stream_coords[min_idx]
            snap_distance_pixels = distances[min_idx]
            
            # 8. Convert the localized chunk coordinates back to global Raster Row/Col
            snap_r = snap_r_chunk + row_start
            snap_c = snap_c_chunk + col_start
            
            # 9. Convert global Row/Col back to UTM coordinates, then to Lat/Lon
            snap_x, snap_y = transform * (snap_c, snap_r)
            snap_lon, snap_lat = transformer_to_wgs84.transform(snap_x, snap_y)
            
            actual_distance_m = snap_distance_pixels * pixel_size_m
            logger.info(f"Success! Snapped to stream at {actual_distance_m:.2f} meters away.")
            
            # 10. Construct and write the standard GeoJSON dict
            logger.info(f"Writing snapped coordinate to: {out_geojson_path}")
            geojson = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [snap_lon, snap_lat] # GeoJSON requires [Lon, Lat]
                        },
                        "properties": {
                            "name": "Canyon Dam Snapped Outlet",
                            "original_lon": dam_lon,
                            "original_lat": dam_lat,
                            "snap_distance_meters": round(actual_distance_m, 2)
                        }
                    }
                ]
            }
            
            with open(out_geojson_path, 'w') as f:
                json.dump(geojson, f, indent=4)

    except Exception as e:
        logger.error(f"An error occurred during snapping: {e}")
        raise

    finally:
        logger.info("Cleaning up memory...")
        gc.collect()


if __name__ == "__main__":
    # Define exact input and output paths
    INPUT_STREAMS = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python\streams.tif"
    OUTPUT_GEOJSON = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python\snapped_outlet.geojson"
    
    # ---------------------------------------------------------
    # IMPORTANT: UPDATE THESE WITH YOUR EXACT COORDINATES (WGS84)
    # ---------------------------------------------------------
    DAM_LONGITUDE = -98.1969   # Replace with actual longitude
    DAM_LATITUDE = 29.8661     # Replace with actual latitude
    
    # Maximum distance (in meters) the algorithm will search for a stream
    SEARCH_RADIUS = 3000.0 
    
    snap_outlet_to_stream(
        streams_path=INPUT_STREAMS, 
        out_geojson_path=OUTPUT_GEOJSON, 
        dam_lon=DAM_LONGITUDE, 
        dam_lat=DAM_LATITUDE,
        search_radius_m=SEARCH_RADIUS
    )