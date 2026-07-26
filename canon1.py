import os
import gc
import logging
import rasterio
import numpy as np
from tqdm import tqdm

# Configure production-level logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def generate_stream_network(facc_path: str, out_streams_path: str, threshold: float) -> None:
    """
    Reads a flow accumulation raster and creates a binary stream network 
    using windowed (block-by-block) processing to prevent RAM overload.
    
    Parameters:
        facc_path (str): Path to input flow_accumulation.tif
        out_streams_path (str): Path to output streams.tif
        threshold (float): Flow accumulation threshold to define a stream
    """
    if not os.path.exists(facc_path):
        logger.error(f"Input flow accumulation file not found: {facc_path}")
        raise FileNotFoundError(f"Missing file: {facc_path}")

    logger.info(f"Starting stream network extraction (Threshold > {threshold})...")

    try:
        with rasterio.open(facc_path) as src:
            # 1. Extract metadata and NoData values
            meta = src.meta.copy()
            src_nodata = src.nodata

            # 2. Update metadata for a memory-efficient binary output
            # We use uint8 (0-255) because it is the smallest data type, saving disk space.
            meta.update({
                'dtype': rasterio.uint8,
                'nodata': 255,          # 255 will represent our NoData areas
                'compress': 'lzw',
                'tiled': True,
                'blockxsize': 256,
                'blockysize': 256
            })

            # 3. Process the math block-by-block (RAM safe)
            logger.info(f"Writing binary stream map to disk: {out_streams_path}")
            with rasterio.open(out_streams_path, 'w', **meta) as dst:
                windows = [window for ij, window in dst.block_windows(1)]
                
                for window in tqdm(windows, desc="Processing chunks", unit="block"):
                    # Read the small chunk of flow accumulation
                    facc_chunk = src.read(1, window=window)
                    
                    # Apply the threshold logic: 1 if > threshold, else 0
                    stream_chunk = np.where(facc_chunk > threshold, 1, 0).astype(np.uint8)
                    
                    # Restore NoData areas so the edges of your map don't become streams
                    if src_nodata is not None:
                        # Handle NaN or exact value matches safely
                        if np.isnan(src_nodata):
                            stream_chunk[np.isnan(facc_chunk)] = 255
                        else:
                            stream_chunk[facc_chunk == src_nodata] = 255
                    
                    # Write the binary chunk to disk
                    dst.write(stream_chunk, 1, window=window)
                    
        logger.info("Stream network successfully extracted and saved.")

    except Exception as e:
        logger.error(f"An error occurred during stream extraction: {e}")
        raise
        
    finally:
        logger.info("Cleaning up memory...")
        gc.collect()

if __name__ == "__main__":
    # Define exact input and output paths
    INPUT_FACC = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python\flow_accumulation.tif"
    OUTPUT_STREAMS = r"C:\Users\Saikat Mohis\Desktop\canyon_dam\python\streams.tif"
    
    # Define your stream initiation threshold here
    # (e.g., 5000 means a cell needs 5000 upstream cells draining into it to become a stream)
    STREAM_THRESHOLD = 5000.0 
    
    generate_stream_network(INPUT_FACC, OUTPUT_STREAMS, STREAM_THRESHOLD)