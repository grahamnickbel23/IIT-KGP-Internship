import os
import warnings
import pandas as pd
import dataretrieval.nwis as nwis

# ============================================================
# 1. Suppress warnings
# ============================================================
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ============================================================
# 2. Define paths
# ============================================================
BASE_DIR = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\hydrograph\50_years_hydrograph_data"
OUTPUT_DIR = os.path.join(BASE_DIR, "hydrograph")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"--> Output Folder: {OUTPUT_DIR}\n")

# ============================================================
# 3. Guadalupe River Stream Gauge Stations
# ============================================================
stations = {
    "08168500": "Guadalupe Rv abv Comal Rv at New Braunfels TX",
    "08169792": "Guadalupe Rv at FM 1117 nr Seguin TX",
    "08166200": "Guadalupe Rv at Kerrville TX",
    "08167800": "Guadalupe Rv at Sattler TX",
    "08176500": "Guadalupe Rv at Victoria TX",
    "08167000": "Guadalupe Rv at Comfort TX",
    "08175800": "Guadalupe Rv at Cuero TX",
    "08165500": "Guadalupe Rv at Hunt TX",
    "08169500": "Guadalupe Rv at New Braunfels TX",
    "08173900": "Guadalupe Rv at Gonzales TX",
    "08177520": "Guadalupe Rv nr Bloomington TX",
    "08167500": "Guadalupe Rv nr Spring Branch TX",
    "08165300": "N Fk Guadalupe Rv nr Hunt TX"
}

# ============================================================
# 4. Download Settings
# ============================================================
START_DATE = "1976-01-01"
END_DATE = "2026-01-01"

# USGS Parameter Code:
# 00060 = Streamflow / Discharge (CFS)
PARAMETER_CODE = "00060"

TOTAL_STATIONS = len(stations)

print("=" * 70)
print(f" STARTING BATCH DOWNLOAD FOR {TOTAL_STATIONS} GUADALUPE STATIONS ")
print("=" * 70)
print()

# ============================================================
# 5. Download Loop
# ============================================================
for index, (station_id, station_name) in enumerate(stations.items(), start=1):

    safe_name = (
        station_name.replace("/", "_")
        .replace("\\", "_")
        .replace(":", "")
        .replace(",", "")
    )

    file_name = f"{station_id}_{safe_name}.csv"
    save_path = os.path.join(OUTPUT_DIR, file_name)

    print(f"[{index}/{TOTAL_STATIONS}] Downloading {station_id} - {station_name}")

    try:
        df, metadata = nwis.get_dv(
            sites=station_id,
            parameterCd=PARAMETER_CODE,
            start=START_DATE,
            end=END_DATE
        )

        if df.empty:
            print("    ⚠ No records found.\n")
            continue

        df = df.reset_index()

        flow_columns = [
            col for col in df.columns
            if "00060" in col and not col.endswith("_cd")
        ]

        if not flow_columns:
            print("    ⚠ Streamflow column not found.\n")
            continue

        flow_column = flow_columns[0]

        df = df[["datetime", flow_column]]
        df.columns = ["Date", "Discharge_CFS"]

        df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

        df.to_csv(save_path, index=False)

        print(
            f"    ✅ Saved {len(df):,} records -> {file_name}"
        )
        print()

    except Exception as e:
        print(f"    ❌ ERROR: {e}")
        print()

# ============================================================
# 6. Completion Message
# ============================================================
print("=" * 70)
print(" ALL DOWNLOADS COMPLETE ")
print(f" Files saved in: {OUTPUT_DIR}")
print("=" * 70)