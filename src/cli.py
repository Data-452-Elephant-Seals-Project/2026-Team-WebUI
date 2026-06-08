import os
import sys
import csv
from datetime import datetime
from pathlib import Path

# --- THE FIX: Temporarily step into src/ to load the models correctly ---
original_cwd = os.getcwd()

# Calculate the path to the src directory relative to this file
src_dir = os.path.dirname(os.path.abspath(__file__))

# Change directory into src so process.py can find the models
os.chdir(src_dir)

# Import the core engine (models will now load perfectly)
from process import process_cropped_image

# Step back out to the original directory so the user's relative paths work
os.chdir(original_cwd)
# -----------------------------------------------------------------------

from roboflow import Roboflow

# Beach Calibration Parameters
BEACH_PARAMS = {
    "AL": {"model": "14", "seal_conf_lvl": 20, "clump_conf_lvl": 40, "overlap": 20, "two-prong_threshold": 10},
    "LS": {"model": "14", "seal_conf_lvl": 20, "clump_conf_lvl": 40, "overlap": 20, "two-prong_threshold": 10},
    "LN": {"model": "16", "seal_conf_lvl": 42, "clump_conf_lvl": 74, "overlap": 18,
           "two-prong_threshold": float("inf")},
    "DC": {"model": "16", "seal_conf_lvl": 14, "clump_conf_lvl": 58, "overlap": 42,
           "two-prong_threshold": float("inf")},
}


def input_folder():
    """Prompts the user to select an image directory."""
    print("\n" + "=" * 50)
    print(" ELEPHANT SEAL DEMOGRAPHIC TRACKER (CLI VERSION)")
    print("=" * 50)

    base_dir = os.getcwd()
    entries = os.listdir('.')
    subdirs = [entry for entry in entries if os.path.isdir(os.path.join(base_dir, entry))]

    print("\nAvailable directories:")
    for sub in subdirs:
        print(f"  |- {sub}")

    folder_name = input('\nEnter the folder name containing beach images (or type "exit"): ').strip()
    if folder_name.lower() == "exit":
        return None

    folder_path = os.path.join(base_dir, folder_name)
    if not os.path.isdir(folder_path):
        print(f"Error: Folder '{folder_path}' not found.")
        return None

    return folder_path


def main():
    folder_path = input_folder()
    if not folder_path:
        return

    # Prompt for Beach
    print("\nAvailable Beaches: AL, LS, LN, DC")
    beach_input = input("Enter Beach Code (e.g., LS): ").strip().upper()
    if beach_input not in BEACH_PARAMS:
        print("Error: Unknown beach code.")
        return

    params = BEACH_PARAMS[beach_input]

    # Initialize Roboflow
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        api_key = input("\nEnter your Roboflow API Key: ").strip()
        if not api_key:
            print("Error: Roboflow API key is required.")
            return

    print("\nConnecting to Roboflow Engine...")
    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace().project("elephant-seals-project-mark-1")
        model = project.version(params["model"]).model
    except Exception as e:
        print(f"Failed to connect to Roboflow: {e}")
        return

    # Filter for valid image formats
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif'))]
    if not image_files:
        print("No valid images found in the selected folder.")
        return

    print(f"\nFound {len(image_files)} images. Beginning batch processing...\n")

    # Tracking metrics
    stats_table = []
    global_counts = {
        "adultmale": 0,
        "adultfemale": 0,
        "weaner": 0,
        "pup": 0,
        "youngseal": 0,
        "total_seals": 0
    }

    # Processing Loop
    for idx, img_name in enumerate(image_files, 1):
        img_path = os.path.join(folder_path, img_name)
        print(f"[{idx}/{len(image_files)}] Processing: {img_name}...")

        try:
            # We use the exact pipeline from process.py
            _, _, stats, _, _, _, _ = process_cropped_image(
                image_path=img_path,
                model=model,
                seal_conf_lvl=params["seal_conf_lvl"],
                clump_conf_lvl=params["clump_conf_lvl"],
                overlap=params["overlap"],
                two_prong_thresh=params["two-prong_threshold"]
            )

            # Record individual image stats
            stats["filename"] = img_name
            stats_table.append(stats)

            # Add to global cumulative counts
            global_counts["adultmale"] += float(stats.get("adultmale", 0))
            global_counts["adultfemale"] += float(stats.get("adultfemale", 0))
            global_counts["weaner"] += float(stats.get("weaner", 0))
            global_counts["pup"] += float(stats.get("pup", 0))
            global_counts["youngseal"] += float(stats.get("youngseal", 0))
            global_counts["total_seals"] += float(stats.get("seals", 0))

        except Exception as e:
            print(f"  -> Error processing {img_name}: {e}")

    # Output Final Report to Terminal
    print("\n" + "=" * 40)
    print(f" FINAL MACRO-POPULATION ESTIMATE ({beach_input})")
    print("=" * 40)
    print(f" Adult Males:    {round(global_counts['adultmale'])}")
    print(f" Adult Females:  {round(global_counts['adultfemale'])}")
    print(f" Weaners:        {round(global_counts['weaner'])}")
    print(f" Pups:           {round(global_counts['pup'])}")
    print(f" Unclassified YS:{round(global_counts['youngseal'])}")
    print("-" * 40)
    print(f" TOTAL SEALS:    {round(global_counts['total_seals'])}")
    print("=" * 40)

    # Save Results to CSV
    csv_filename = f"{beach_input}_batch_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    try:
        with open(csv_filename, 'w', newline='') as f:
            fieldnames = ["timestamp", "filename", "seals", "adultmale", "adultfemale", "pup", "weaner", "youngseal",
                          "juvenile"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in stats_table:
                writer.writerow(row)
        print(f"\nSuccess! Detailed breakdown saved to: {csv_filename}")
    except Exception as e:
        print(f"Error saving CSV: {e}")


if __name__ == "__main__":
    main()