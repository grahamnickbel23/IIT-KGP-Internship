import os
import rasterio
from whitebox.whitebox_tools import WhiteboxTools

def run_catchment_delineation(input_filename):
    print("--- STEP 0: STARTING DATA INTEGRITY CHECK ---")
    working_dir = os.path.dirname(os.path.abspath(__file__))
    input_tif = os.path.join(working_dir, input_filename)
    
    if not os.path.exists(input_tif):
        print(f"❌ Error: The file '{input_filename}' was not found.")
        return

    try:
        with rasterio.open(input_tif) as src:
            print("✅ File successfully opened by GIS driver.")
            print(f"📊 Dimensions: Width={src.width}, Height={src.height} (~{src.width * src.height / 1e6:.1f} Million Pixels)")
            print(f"🌐 CRS: {src.crs}")
            
            orig_cell_size = abs(src.res[0])
            target_cell_size = orig_cell_size * 4
            print(f"📏 Original cell size: {orig_cell_size:.6f} -> Target downsampled cell size: {target_cell_size:.6f}")
            
        print("🎉 [STEP 0 PASSED]: File is healthy!\n")
    except Exception as e:
        print(f"❌ DATA INTEGRITY FAULT: {e}")
        return

    print("--- STARTING FAST HYDROLOGICAL PIPELINE ---")
    wbt = WhiteboxTools()
    wbt.set_working_dir(working_dir)
    wbt.set_verbose_mode(True)

    resampled_dem = "dem_resampled.tif"
    filled_dem = "dem_filled.tif"
    flow_dir = "flow_direction.tif"
    flow_acc = "flow_accumulation.tif"
    streams = "streams_extracted.tif"
    catchments = "final_catchments.tif"

    # Step 1: Resample to fit safely inside 16GB RAM
    print("\n⚡ Step 1/5: Downsampling heavy raster grid for safe RAM execution...")
    wbt.resample(inputs=input_filename, output=resampled_dem, cell_size=target_cell_size, method="bilinear")

    # Step 2: Fast Filling
    print("\n⏳ Step 2/5: Resolving depressions using FAST FILLING...")
    wbt.fill_depressions(dem=resampled_dem, output=filled_dem)

    # Step 3: D8 Flow Pointer
    print("\n⏳ Step 3/5: Calculating D8 flow direction landscape pointers...")
    wbt.d8_pointer(dem=filled_dem, output=flow_dir)

    # Step 4: Flow Accumulation
    print("\n⏳ Step 4/5: Accumulating pixel volume to find drainage channels...")
    wbt.d8_flow_accumulation(i=filled_dem, output=flow_acc, out_type="cells")

    # Step 5: Extract Streams & Basins
    print("\n⏳ Step 5/5: Delineating catchments based on flow channels...")
    wbt.extract_streams(flow_accum=flow_acc, output=streams, threshold=25000.0)
    wbt.subbasins(d8_pntr=flow_dir, streams=streams, output=catchments)

    print("\n🚀 CORE PIPELINE COMPLETE!")
    print(f"Generated layers in folder:\n 1. {resampled_dem}\n 2. {filled_dem}\n 3. {flow_dir}\n 4. {flow_acc}\n 5. {streams}\n 6. {catchments}")

if __name__ == "__main__":
    # Tell your friend to change this filename if their TIF has a different name!
    target_file = "Guadalupe_Actual_DEM.tif" 
    run_catchment_delineation(target_file)