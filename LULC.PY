import matplotlib.pyplot as plt
import numpy as np
import rasterio

file_path = "Guadalupe_LULC_Final.tif"

with rasterio.open(file_path) as src:
    # Read data and get pixel resolution
    lulc_matrix = src.read(1)
    transform = src.transform
    pixel_width = abs(transform[0])
    pixel_height = abs(transform[4])

    # Calculate area of a single pixel in square kilometers
    pixel_area_km2 = (pixel_width * pixel_height) / 1_000_000

    print("--- EXTRACTING LAND COVER STATISTICS ---")

    # Define our target groups based on your list
    categories = {
        "Water Bodies": [11],
        "Forests / Woodlands": [41, 42, 43],
        "Shrub & Grasslands": [52, 71],
        "Wetlands": [90, 95],
        "Developed / Towns": [21, 22, 23, 24],
        "Agriculture": [81, 82],
    }

    # Dictionary to hold total areas
    area_results = {}

    for name, codes in categories.items():
        # Count pixels matching the category codes
        pixel_count = np.isin(lulc_matrix, codes).sum()
        # Calculate total area
        total_area = pixel_count * pixel_area_km2
        area_results[name] = total_area
        print(f"{name}: {total_area:.2f} sq km")

    print("----------------------------------------\n")

    # --- VISUALIZATION MASKING WITH HUMAN FEATURES ---
    print("Generating your complete landscape map...")

    # Create an empty visual map (zeros)
    # 0 = Outer Background
    visual_map = np.zeros_like(lulc_matrix, dtype=np.uint8)

    # Assign a unique number ID to every class layer
    visual_map[np.isin(lulc_matrix, [11])] = 1  # Water -> Blue
    visual_map[np.isin(lulc_matrix, [41, 42, 43])] = 2  # Forests -> Dark Green
    visual_map[np.isin(lulc_matrix, [52, 71])] = 3  # Grasslands -> Light Green/Yellow
    visual_map[np.isin(lulc_matrix, [90, 95])] = 4  # Wetlands -> Teal
    visual_map[np.isin(lulc_matrix, [21, 22, 23, 24])] = 5  # Cities/Towns -> Red
    visual_map[np.isin(lulc_matrix, [81, 82])] = 6  # Agriculture -> Charcoal/Black

    # Setup the color scheme array
    # ID:       0          1          2          3          4          5          6
    # Label:    Bkggnd     Water      Forest     Grassland  Wetland    Cities     Agri
    colors = [
        "#f2f2f2",
        "#1f77b4",
        "#2ca02c",
        "#bcbd22",
        "#17becf",
        "#d62728",
        "#333333",
    ]
    cmap = plt.cm.colors.ListedColormap(colors)

    # Plot the results
    plt.figure(figsize=(12, 10))
    plt.imshow(visual_map, cmap=cmap)

    # Add a comprehensive legend including human impact classes
    labels = [
        "Background",
        "Water",
        "Forests",
        "Shrub/Grasslands",
        "Wetlands",
        "Cities / Roads (Developed)",
        "Agriculture / Crops",
    ]
    patches = [
        plt.plot(
            [],
            [],
            marker="s",
            ms=10,
            ls="",
            mec=None,
            color=colors[i],
            label=labels[i],
        )[0]
        for i in range(1, 7)
    ]

    plt.legend(handles=patches, loc="lower left", fontsize=10)
    plt.title(
        "Guadalupe River Basin - Full Land Cover & Human Impact Analysis",
        fontsize=14,
    )
    plt.axis("off")  # Hide pixel coordinates for clean look

    # --- SAVE THE COMPLETE IMAGE DIRECTLY ---
    output_filename = "Guadalupe_Full_Landscape_saikat.png"
    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    print(
        f"Success! Complete map saved directly to your folder as: {output_filename}"
    )

    print("Displaying map window...")
    plt.show()