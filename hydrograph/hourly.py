import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS
# ============================================================

INPUT_FOLDER = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\hydrograph\hourly_hydrograph_data"

OUTPUT_FOLDER = r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\hydrograph\hourly_hydrograph"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

WINDOW_HOURS = 72
TOP_EVENTS = 5

# ============================================================
# TIMES NEW ROMAN FOR EVERYTHING
# ============================================================

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.titlesize"] = 18
plt.rcParams["axes.labelsize"] = 16
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 13
plt.rcParams["legend.fontsize"] = 11

# ============================================================
# EXTRACT EVENT
# ============================================================

def extract_event(df, peak_idx, window=72):

    start_idx = peak_idx - window
    end_idx = peak_idx + window

    if start_idx < 0 or end_idx >= len(df):
        return None

    event = df.iloc[start_idx:end_idx + 1].copy()

    event["RelativeHour"] = np.arange(-window, window + 1)

    return event


# ============================================================
# FIND TOP 5 INDEPENDENT EVENTS
# ============================================================

def find_top_events(df, n_events=5, window=72):

    temp_df = df.copy()

    events = []

    for _ in range(n_events):

        if temp_df["Discharge_CFS"].isna().all():
            break

        peak_idx = temp_df["Discharge_CFS"].idxmax()

        event = extract_event(df, peak_idx, window)

        if event is not None:
            peak_time = df.loc[peak_idx, "DateTime"]
            events.append({
                "event": event,
                "peak_time": peak_time
            })

        # Remove ±72 hrs around selected peak
        start_remove = max(0, peak_idx - window)
        end_remove = min(len(temp_df) - 1, peak_idx + window)

        temp_df.loc[start_remove:end_remove, "Discharge_CFS"] = np.nan

    return events


# ============================================================
# FIND JUNE-JULY 2025 EVENT
# ============================================================

def find_2025_event(df, window=72):

    event_2025 = df[
        (df["DateTime"] >= "2025-06-01") &
        (df["DateTime"] <= "2025-07-31 23:59:59")
    ]

    if len(event_2025) == 0:
        return None

    peak_idx = event_2025["Discharge_CFS"].idxmax()

    return extract_event(df, peak_idx, window)


# ============================================================
# TITLE AND FILE NAME PARSING
# ============================================================

def create_title_and_filename(station_name):

    # ---------------------------
    # CLEAN TITLE
    # ---------------------------

    raw_desc = station_name.split("_", 1)[1] if "_" in station_name else station_name

    clean_title_desc = (
        raw_desc.replace("_HOURLY", "")
                .replace("_", " ")
                .replace("Rv", "River")
                .replace("nr", "near")
                .replace("N Fk", "North Fork")
                .replace("TX", "")
    )

    clean_title_desc = " ".join(clean_title_desc.split())

    dynamic_plot_title = (
        f"30-Years Hydrograph Analysis for the {clean_title_desc}"
    )

    # ------------------------------------
    # OUTPUT PNG NAME
    # ------------------------------------

    filename_desc = (
        raw_desc.replace("Guadalupe_Rv", "Guadalupe_river")
        .replace("Guadalupe Rv", "Guadalupe_river")
        .replace("Comal_Rv", "Comal_river")
        .replace("Comal Rv", "Comal_river")
        .replace("_at_", "_")
        .replace("_nr_", "_")
        .replace("_TX", "")
        .replace("_HOURLY", "")
    )

    while "__" in filename_desc:
        filename_desc = filename_desc.replace("__", "_")

    gauge_id = station_name.split("_")[0]

    location_parts = filename_desc.split("_")

    if len(location_parts) >= 2:
        final_location = location_parts[-1]
        river_name = "_".join(location_parts[:-1])
        clean_output_filename = (
            f"{gauge_id}_{river_name}_{final_location}.png"
        )
    else:
        clean_output_filename = f"{gauge_id}_{filename_desc}.png"

    return dynamic_plot_title, clean_output_filename


# ============================================================
# PROCESS ALL STATIONS
# ============================================================

csv_files = sorted(
    [f for f in os.listdir(INPUT_FOLDER) if f.endswith(".csv")]
)

print(f"\nFound {len(csv_files)} station files.\n")

for csv_file in csv_files:

    try:

        print(f"Processing: {csv_file}")

        file_path = os.path.join(INPUT_FOLDER, csv_file)

        df = pd.read_csv(file_path)

        # ------------------------------------
        # READ DATA
        # ------------------------------------

        df["DateTime"] = pd.to_datetime(
            df["DateTime"],
            utc=True,
            errors="coerce"
        )

        df["Discharge_CFS"] = pd.to_numeric(
            df["Discharge_CFS"],
            errors="coerce"
        )

        df = df.dropna()

        df = df.sort_values("DateTime").reset_index(drop=True)

        station_name = os.path.splitext(csv_file)[0]

        # ------------------------------------
        # FIND TOP 5 EVENTS
        # ------------------------------------

        top_events = find_top_events(
            df,
            n_events=TOP_EVENTS,
            window=WINDOW_HOURS
        )

        # ------------------------------------
        # FIND 2025 EVENT
        # ------------------------------------

        event_2025 = find_2025_event(
            df,
            window=WINDOW_HOURS
        )

        # ------------------------------------
        # BUILD MEAN HYDROGRAPH
        # ------------------------------------

        mean_events = []

        for e in top_events:
            mean_events.append(
                e["event"]["Discharge_CFS"].values
            )

        if event_2025 is not None:
            mean_events.append(
                event_2025["Discharge_CFS"].values
            )

        mean_hydrograph = None

        if len(mean_events) > 0:

            valid_events = [
                arr for arr in mean_events
                if len(arr) == (2 * WINDOW_HOURS + 1)
            ]

            if len(valid_events) > 0:
                mean_hydrograph = np.mean(
                    np.array(valid_events),
                    axis=0
                )

        # ------------------------------------
        # PLOT
        # ------------------------------------

        fig, ax = plt.subplots(
            figsize=(14, 8)
        )

        colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd"
        ]

        # Top 5 Events
        for i, item in enumerate(top_events):
            
            event = item["event"]
            peak_time = item["peak_time"]

            legend_label = (
                f"Event: {peak_time.strftime('%Y-%m-%d %H:%M')}"
            )

            ax.plot(
                event["RelativeHour"],
                event["Discharge_CFS"],
                linewidth=2,
                color=colors[i % len(colors)],
                label=legend_label
            )

        # 2025 Event
        if event_2025 is not None:

            peak_2025_time = df.loc[
                event_2025["Discharge_CFS"].idxmax(),
                "DateTime"
            ]

            ax.plot(
                event_2025["RelativeHour"],
                event_2025["Discharge_CFS"],
                color="darkorange",
                linewidth=3,
                label=f"2025 Event: {peak_2025_time.strftime('%Y-%m-%d %H:%M')}"
            )

        # Mean Hydrograph
        if mean_hydrograph is not None:

            ax.plot(
                np.arange(-72, 73),
                mean_hydrograph,
                color="black",
                linestyle="--",
                linewidth=4,
                label="Mean Hydrograph"
            )

        # Peak marker
        ax.axvline(
            x=0,
            color="red",
            linestyle=":",
            linewidth=2
        )

        # ------------------------------------
        # TITLES
        # ------------------------------------

        plot_title, output_filename = (
            create_title_and_filename(station_name)
        )

        ax.set_title(
            plot_title,
            fontweight="bold"
        )

        ax.set_xlabel(
            "Time in Hours",
            fontweight="bold"
        )

        ax.set_ylabel(
            "Peak Discharge (ft³/s)",
            fontweight="bold"
        )

        ax.set_xlim(-72, 72)

        ax.set_xticks(
            np.arange(-72, 73, 12)
        )

        ax.grid(
            True,
            linestyle=":",
            alpha=0.5
        )

        ax.legend(
            loc="upper right",
            frameon=True,
            fancybox=True,
            shadow=False,
            prop={"family": "Times New Roman", "size": 11}
        )

        plt.tight_layout()

        # ------------------------------------
        # SAVE
        # ------------------------------------

        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_filename
        )

        plt.savefig(
            output_path,
            dpi=600,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {output_filename}")

    except Exception as e:

        print(f"ERROR in {csv_file}")
        print(str(e))

print("\nAll hydrographs generated successfully.")