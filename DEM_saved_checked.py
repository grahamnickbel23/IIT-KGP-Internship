import os
import rasterio
import matplotlib.pyplot as plt
import numpy as np

def visualize_and_save_results():
    working_dir = os.path.dirname(os.path.abspath(__file__))
    
    dem_path = os.path.join(working_dir, "dem_resampled.tif")
    streams_path = os.path.join(working_dir, "streams_extracted.tif")
    catchments_path = os.path.join(working_dir, "final_catchments.tif")
    
    # Define the final output image path
    output_image_path = os.path.join(working_dir, "guadalupe_catchment_delineation.png")
    
    print("--- GENERATING PROFESSOR-GRADE HYDROLOGY MAPS ---")
    
    if not os.path.exists(dem_path) or not os.path.exists(catchments_path) or not os.path.exists(streams_path):
        print("❌ Error: Missing generated output files. Please run saikat.py first.")
        return
    
    # Read layers and catch dynamic background NoData baseline values
    with rasterio.open(dem_path) as dem_src:
        dem_data = dem_src.read(1).astype(float)
        min_val = np.nanmin(dem_data)
        
    with rasterio.open(catchments_path) as cat_src:
        catchments_data = cat_src.read(1).astype(float)
        
    with rasterio.open(streams_path) as strm_src:
        streams_data = strm_src.read(1).astype(float)

    # Perfect Masking: Clean out the flat edge noise stripes
    mask_condition = (dem_data <= min_val + 10) | (dem_data == 0)
    
    dem_data[mask_condition] = np.nan
    catchments_data[mask_condition] = np.nan
    streams_data[mask_condition] = np.nan
    
    streams_cleaned = np.where(streams_data > 0, 1, np.nan)

    print("🎨 Rendering clean map layouts...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    
    # Plot 1: Clean Catchment Mosaic
    axes[0].set_title("Delineated Catchment Basins\nGuadalupe River Basin", fontsize=12, fontweight='bold', pad=10)
    axes[0].set_facecolor('#eaeaea')
    axes[0].imshow(catchments_data, cmap="tab20") 
    axes[0].axis('off')
    
    # Plot 2: Clean River Drainage Paths
    axes[1].set_title("Simulated Water Flow Channels (Streams)\nGuadalupe River Basin", fontsize=12, fontweight='bold', pad=10)
    axes[1].set_facecolor('#eaeaea')
    axes[1].imshow(dem_data, cmap="gist_earth", alpha=0.5) 
    axes[1].imshow(streams_cleaned, cmap="Blues_r") 
    axes[1].axis('off')
    
    plt.tight_layout()
    
    # --- AUTOMATIC DOWNLOAD/SAVE STEP ---
    # bbox_inches='tight' ensures the titles and legends don't get cut off on download
    print(f"💾 Saving high-resolution map snapshot to folder...")
    plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
    print(f"✅ Image successfully saved as: {output_image_path}")
    
    print("🚀 Displaying maps interactive pop-up window...")
    plt.show()

if __name__ == "__main__":
    visualize_and_save_results()