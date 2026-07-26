import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.optimize import curve_fit

# ==========================================================
# SET GLOBAL GRAPH FONT TO TIMES NEW ROMAN
# ==========================================================
plt.rcParams['font.family'] = 'Times New Roman'

# ==========================================================
# SUPPRESS WARNINGS
# ==========================================================
warnings.filterwarnings("ignore")

# ==========================================================
# DATA LOADER
# ==========================================================
def load_and_clean_data(file_path):

    df = pd.read_csv(file_path)

    df.columns = [col.strip() for col in df.columns]

    date_col = next(
        (
            c for c in df.columns
            if c.lower() in ["date", "datetime", "time"]
        ),
        df.columns[0]
    )

    value_col = next(
        (
            c for c in df.columns
            if c.lower() in [
                "value",
                "flow",
                "discharge",
                "discharge_cfs"
            ]
        ),
        df.columns[1]
    )

    df = df.rename(
        columns={
            date_col: "date",
            value_col: "value"
        }
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "value"]
    )

    df = df.sort_values(
        "date"
    ).reset_index(drop=True)

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    df["value"] = df["value"].interpolate(
        method="linear"
    )

    df = df.dropna()

    return df


# ==========================================================
# BASEFLOW SEPARATION
# ==========================================================
def separate_baseflow(df, alpha=0.925):

    df["quickflow"] = 0.0

    y = 0.0

    for i in range(1, len(df)):

        q_curr = df.loc[i, "value"]
        q_prev = df.loc[i - 1, "value"]

        y = (
            alpha * y
            + ((1 + alpha) / 2)
            * (q_curr - q_prev)
        )

        df.loc[i, "quickflow"] = max(0.0, y)

    df["baseflow"] = np.maximum(
        0.0,
        df["value"] - df["quickflow"]
    )

    return df


# ==========================================================
# FLOOD EVENT EXTRACTION
# ==========================================================
def extract_flood_events(
    df,
    min_distance_days=90,
    num_peaks=5,
    window_days=15
):

    peaks, _ = find_peaks(
        df["quickflow"],
        distance=min_distance_days,
        prominence=df["quickflow"].std() * 1.5
    )

    if len(peaks) == 0:
        raise ValueError(
            "No significant flood peaks found."
        )

    peak_flows = df.loc[
        peaks,
        "quickflow"
    ].values

    top_peak_indices = peaks[
        np.argsort(peak_flows)[-num_peaks:]
    ]

    events = []

    for idx in top_peak_indices:

        start_idx = max(
            0,
            idx - window_days
        )

        end_idx = min(
            len(df),
            idx + window_days
        )

        event_slice = df.iloc[
            start_idx:end_idx
        ].copy()

        events.append(
            (
                df.loc[idx, "date"],
                event_slice,
                idx
            )
        )

    return events


# ==========================================================
# EVENT NORMALIZATION
# ==========================================================
def normalize_event(
    event_df,
    peak_global_idx
):

    peak_row = event_df.loc[
        peak_global_idx
    ]

    peak_time = peak_row["date"]
    peak_flow = peak_row["quickflow"]

    if peak_flow <= 0:
        return None

    event_df["relative_time_hours"] = (
        event_df["date"] - peak_time
    ).dt.total_seconds() / 3600.0

    event_df["normalized_flow"] = (
        event_df["quickflow"]
        / peak_flow
        * 100.0
    )

    return event_df[
        [
            "relative_time_hours",
            "normalized_flow"
        ]
    ]


# ==========================================================
# GAMMA MODEL
# ==========================================================
def gamma_hydrograph_model(
    t,
    n,
    To,
    beta
):

    val = (
        t + beta
    ) / np.maximum(To, 0.1)

    val = np.clip(
        val,
        0,
        50
    )

    return (
        100.0
        * (val ** (n - 1))
        * np.exp(-val + (n - 1))
    )


# ==========================================================
# MAIN PROCESSING
# ==========================================================
def main():

    INPUT_FOLDER = (
        r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\hydrograph\50_years_hydrograph_data"
    )

    OUTPUT_FOLDER = (
        r"C:\Users\Saikat Mohis\Desktop\IIT-KGP-FINAL\hydrograph\50_years_hydrograph"
    )

    os.makedirs(
        OUTPUT_FOLDER,
        exist_ok=True
    )

    csv_files = sorted(
        [
            f for f in os.listdir(INPUT_FOLDER)
            if f.lower().endswith(".csv")
        ]
    )

    print("=" * 80)
    print(f"FOUND {len(csv_files)} CSV FILES")
    print("=" * 80)

    for i, csv_file in enumerate(csv_files, start=1):

        station_name = os.path.splitext(
            csv_file
        )[0]

        csv_path = os.path.join(
            INPUT_FOLDER,
            csv_file
        )

        print(
            f"\n[{i}/{len(csv_files)}] "
            f"{station_name}"
        )

        try:

            # ---------------------------
            # DYNAMIC TITLE & FILENAME PARSING
            # ---------------------------
            # Extract the description part (e.g., "Guadalupe Rv at Kerrville TX")
            raw_desc = station_name.split("_", 1)[1] if "_" in station_name else station_name
            
            # 1. Clean for the Plot Title (Readable, Proper English)
            clean_title_desc = (
                raw_desc.replace("Rv", "River")
                        .replace("TX", "")
                        .replace("nr", "near")
                        .replace("N Fk", "North Fork")
                        .strip()
            )
            clean_title_desc = " ".join(clean_title_desc.split()) # Remove extra spaces
            
            dynamic_plot_title = f"30-Years Hydrograph Analysis for the {clean_title_desc}"

            # 2. Clean for the Output PNG Filename (Underscores, no messy abbreviations)
            filename_desc = (
                raw_desc.replace("N Fk", "N_Fk") # Keeps North Fork distinct!
                        .replace("Guadalupe Rv", "Guadalupe_river")
                        .replace("Comal Rv", "Comal_river")
                        .replace(" at ", "_")
                        .replace(" nr ", "_")
                        .replace(" TX", "")
                        .replace(" ", "_")
            )
            # Clean up any double underscores just in case
            while "__" in filename_desc:
                filename_desc = filename_desc.replace("__", "_")
                
            gauge_id = station_name.split("_")[0]
            clean_output_filename = f"{gauge_id}_{filename_desc}.png"


            # ---------------------------
            # LOAD DATA
            # ---------------------------
            df = load_and_clean_data(
                csv_path
            )

            # ---------------------------
            # BASEFLOW
            # ---------------------------
            df = separate_baseflow(df)

            # ---------------------------
            # EVENTS
            # ---------------------------
            events = extract_flood_events(
                df,
                min_distance_days=90,
                num_peaks=5,
                window_days=15
            )

            plt.figure(
                figsize=(10, 6)
            )

            all_events = []

            for (
                date,
                event_slice,
                peak_idx
            ) in events:

                norm_df = normalize_event(
                    event_slice,
                    peak_idx
                )

                if norm_df is None:
                    continue

                all_events.append(
                    norm_df
                )

                plt.plot(
                    norm_df[
                        "relative_time_hours"
                    ],
                    norm_df[
                        "normalized_flow"
                    ],
                    alpha=0.4,
                    lw=1.2,
                    label=f"Event: {date.strftime('%Y-%m-%d')}"
                )

            if len(all_events) == 0:
                print(
                    "No valid events found."
                )
                plt.close()
                continue

            # ---------------------------
            # MEDIAN HYDROGRAPH
            # ---------------------------
            common_t = np.linspace(
                -240,
                240,
                500
            )

            interpolated = []

            for ev in all_events:

                interp_y = np.interp(
                    common_t,
                    ev[
                        "relative_time_hours"
                    ],
                    ev[
                        "normalized_flow"
                    ],
                    left=0,
                    right=0
                )

                interpolated.append(
                    interp_y
                )

            median_flow = np.median(
                interpolated,
                axis=0
            )

            plt.plot(
                common_t,
                median_flow,
                color="black",
                linewidth=3,
                linestyle="--",
                label="Median Hydrograph"
            )

            # ---------------------------
            # GAMMA FIT
            # ---------------------------
            try:

                popt, _ = curve_fit(
                    gamma_hydrograph_model,
                    common_t,
                    median_flow,
                    p0=[4, 48, 100],
                    maxfev=10000
                )

                n_opt, To_opt, beta_opt = popt

                fitted_gamma = (
                    gamma_hydrograph_model(
                        common_t,
                        n_opt,
                        To_opt,
                        beta_opt
                    )
                )

                plt.plot(
                    common_t,
                    fitted_gamma,
                    color="red",
                    linewidth=2.5,
                    label=(
                        f"Gamma Fit\n"
                        f"(n={n_opt:.2f}, "
                        f"To={To_opt:.1f} hrs)"
                    )
                )

            except Exception as e:

                print(
                    f"Gamma fitting failed: {e}"
                )

            # ---------------------------
            # FIGURE FORMAT
            # ---------------------------
            
            # Apply the dynamic title we generated at the top of the loop!
            plt.title(
                dynamic_plot_title,
                fontsize=11,
                fontweight="bold"
            )

            plt.xlabel(
                "Time in Hours"
            )

            plt.ylabel(
                "Peak Discharge ft³/s"
            )

            plt.xlim([-240, 240])
            plt.ylim([0, 110])

            plt.grid(
                True,
                linestyle=":",
                alpha=0.6
            )

            plt.legend(
                fontsize=8
            )

            # ---------------------------
            # SAVE OUTPUT
            # ---------------------------
            output_png = os.path.join(
                OUTPUT_FOLDER,
                clean_output_filename
            )

            plt.savefig(
                output_png,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()

            print(
                f"✅ Saved: {output_png}"
            )

        except Exception as e:

            print(
                f"❌ Failed: {e}"
            )

    print("\n" + "=" * 80)
    print("ALL STATIONS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()