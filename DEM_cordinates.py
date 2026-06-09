import os
import re
import rasterio
import matplotlib.pyplot as plt
import numpy as np

def parse_dms_to_dd(dms_string):
    """Parses DMS text format to Decimal Degrees safely."""
    pattern = r"(\d+)\s*°\s*(\d+)\s*'\s*(\d+)\s*\"\s*([NSEWnsew])"
    matches = re.findall(pattern, dms_string)
    if len(matches) != 2: return None, None
        
    decoded_coords = []
    for deg, mnt, sec, direction in matches:
        dd = float(deg) + (float(mnt) / 60.0) + (float(sec) / 3600.0)
        if direction.upper() in ['S', 'W']: dd = -dd
        decoded_coords.append(dd)
    return decoded_coords[0], decoded_coords[1]

def trace_watershed_flooding(acc_matrix, start_row, start_col):
    """
    Traces the upstream network by finding connected pixels that have 
    smaller flow accumulation values than the current cell channel segment.
    """
    rows, cols = acc_matrix.shape
    mask = np.zeros((rows, cols), dtype=np.uint8)
    
    queue = [(start_row, start_col)]
    mask[start_row, start_col] = 1
    
    # Check all 8 neighboring pixels
    neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    
    while queue:
        curr_r, curr_c = queue.pop(0)
        curr_val = acc_matrix[curr_r, curr_c]
        
        for dr, dc in neighbors:
            nr, nc = curr_r + dr, curr_c + dc
            
            if 0 <= nr < rows and 0 <= nc < cols:
                if mask[nr, nc] == 0:
                    neighbor_val = acc_matrix[nr, nc]
                    
                    # If the neighbor cell has a smaller accumulation value,
                    # it means it is a headwater stream feeding down into this point
                    if neighbor_val > 100 and neighbor_val <= curr_val * 1.05:
                        mask[nr, nc] = 1
                        queue.append((nr, nc))
    return mask

def run_coordinate_delineation():
    WORKING_DIR = os.path.dirname(os.path.abspath(__file__))
    DEM_PATH = os.path.join(WORKING_DIR, "dem_resampled.tif")
    FLOW_ACC_PATH = os.path.join(WORKING_DIR, "flow_accumulation.tif")
    STREAMS_PATH = os.path.join(WORKING_DIR, "streams_extracted.tif")

    print("--- PROFESSOR COORDINATE GATEWAY MODE ---")
    if not os.path.exists(DEM_PATH) or not os.path.exists(FLOW_ACC_PATH):
        print("❌ Error: Missing generated raster files. Please run saikat.py first.")
        return

    print("\n📝 Paste or type your DMS coordinates into the terminal line:")
    raw_input_str = input("👉 Enter Input: ")
    input_lat, input_lon = parse_dms_to_dd(raw_input_str)
    
    if input_lat is None or input_lon is None:
        print("❌ Formatting Error! Please check your string markers.")
        return

    with rasterio.open(DEM_PATH) as src:
        dem_data = src.read(1).astype(float)
        min_val = np.nanmin(dem_data)
        click_row, click_col = src.index(input_lon, input_lat)
        raster_transform = src.transform

    with rasterio.open(FLOW_ACC_PATH) as src:
        acc_data = src.read(1).astype(float)

    with rasterio.open(STREAMS_PATH) as src:
        streams_data = src.read(1).astype(float)

    mask_condition = (dem_data <= min_val + 10) | (dem_data == 0)
    dem_data[mask_condition] = np.nan
    streams_cleaned = np.where((streams_data > 0) & (~mask_condition), 1, np.nan)

    # Neighborhood Snapping Tool
    snap_radius = 8  
    row, col = click_row, click_col
    max_acc = acc_data[click_row, click_col]
    
    row_start = max(0, click_row - snap_radius)
    row_end = min(dem_data.shape[0], click_row + snap_radius + 1)
    col_start = max(0, click_col - snap_radius)
    col_end = min(dem_data.shape[1], click_col + snap_radius + 1)
    
    for r in range(row_start, row_end):
        for c in range(col_start, col_end):
            if acc_data[r, c] > max_acc:
                max_acc = acc_data[r, c]
                row, col = r, c

    print(f"\n🎯 Target Node Locked! (Row={row}, Col={col})")
    print("⏳ Delineating upstream river network system components directly in RAM...")

    # Generate the upstream catchment area using the flow accumulation values
    upstream_mask = trace_watershed_flooding(acc_data, row, col)
    
    catchment_zone = np.where((upstream_mask == 1) & (~mask_condition), 1, np.nan)
    upstream_streams = np.where((upstream_mask == 1) & (streams_cleaned == 1), 1, np.nan)

    print("🎨 Rendering complete map layout view...")
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_facecolor('#eaeaea')
    
    ax.imshow(dem_data, cmap="gist_earth", alpha=0.4)
    ax.imshow(streams_cleaned, cmap="Blues_r", alpha=0.15) 
    
    # Render the upstream catchment basin components in high-contrast red
    ax.imshow(catchment_zone, cmap="Reds", alpha=0.3)          
    ax.imshow(upstream_streams, cmap="autumn", alpha=1.0)       
    
    # Plot target reference marker
    ax.scatter([col], [row], color='#7cfc00', s=200, edgecolors='black', linewidth=2, label="Pour Point Outlet", zorder=6)
    
    ax.set_title(f"📍 Downstream Storage Catchment Network Map\nAll highlighted channels drain directly into the Green Node", fontsize=11, fontweight='bold', pad=15)
    ax.axis('off')
    plt.legend(loc="lower left")
    plt.show()

if __name__ == "__main__":
    run_coordinate_delineation()