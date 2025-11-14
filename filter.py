import os
import shutil
import glob

# ============================
# USER CONFIG
# ============================

# Set to False to actually delete files. 
# Set to True to only see what *would* be deleted.
DRY_RUN = False

# The "ground truth" folder. We will only keep items that match folder names in here.
cam_base_dir = "/fs/scratch/PAS3184/v3_cam/UniFormerV2/appearance_k400_16frames_beginning_nosplitsampling/Ja Morant"

# The folders to clean up
pred_dir = "./output/predictions"
vis_dir = "./output/visualization"

# ============================
# SCRIPT
# ============================

print("--- Starting Cleanup Script ---")
if DRY_RUN:
    print("WARNING: DRY_RUN is True. No files will be deleted. Set to False to run for real.")

# --- 1. Get the "Allow List" of valid video IDs ---
try:
    # Find all subdirectories in the cam_base_dir
    allowed_folders = glob.glob(os.path.join(cam_base_dir, "*/"))
    # Get just the folder name (e.g., "002" from ".../Al_Horford/002/")
    allowed_video_ids = set(os.path.basename(os.path.normpath(f)) for f in allowed_folders)
    
    if not allowed_video_ids:
        print(f"CRITICAL ERROR: Found 0 video folders in {cam_base_dir}. Stopping.")
        exit()
        
    print(f"\nFound {len(allowed_video_ids)} valid video IDs in {cam_base_dir}.")
    print(f"Example IDs: {list(allowed_video_ids)[:5]}")

except FileNotFoundError:
    print(f"CRITICAL ERROR: Cannot find cam_base_dir: {cam_base_dir}")
    exit()


# --- 2. Clean the Predictions Directory (output/predictions) ---
print(f"\n--- Cleaning Predictions Directory: {pred_dir} ---")
deleted_preds = 0
kept_preds = 0

try:
    for filename in os.listdir(pred_dir):
        if filename.endswith(".json"):
            # Get video ID from filename (e.g., "002" from "002.json")
            video_id = os.path.splitext(filename)[0]
            file_path = os.path.join(pred_dir, filename)
            
            if video_id not in allowed_video_ids:
                print(f"  [DELETING] {filename} (ID '{video_id}' not in allowed list)")
                deleted_preds += 1
                if not DRY_RUN:
                    try:
                        os.remove(file_path)
                    except Exception as e:
                        print(f"    ERROR: Could not delete {file_path}: {e}")
            else:
                # print(f"  [KEEPING]  {filename}") # Uncomment for very verbose output
                kept_preds += 1

except FileNotFoundError:
    print(f"  WARNING: Predictions directory not found at {pred_dir}. Skipping.")


# --- 3. Clean the Visualization Directory (output/visualization) ---
print(f"\n--- Cleaning Visualization Directory: {vis_dir} ---")
deleted_vis = 0
kept_vis = 0

try:
    # We list all items in the vis_dir
    for item_name in os.listdir(vis_dir):
        item_path = os.path.join(vis_dir, item_name)
        
        # --- MODIFIED: Only checking for .mp4 files ---
        if os.path.isfile(item_path) and item_name.endswith(".mp4"):
            # Get video ID from filename (e.g., "002" from "002.mp4")
            video_id = os.path.splitext(item_name)[0]
            
            if video_id not in allowed_video_ids:
                print(f"  [DELETING FILE] {item_name} (ID '{video_id}' not in allowed list)")
                deleted_vis += 1
                if not DRY_RUN:
                    try:
                        os.remove(item_path) # Use os.remove for a file
                    except Exception as e:
                        print(f"    ERROR: Could not delete file {item_path}: {e}")
            else:
                # print(f"  [KEEPING FILE]  {item_name}") # Uncomment for very verbose output
                kept_vis += 1

except FileNotFoundError:
    print(f"  WARNING: Visualization directory not found at {vis_dir}. Skipping.")

# --- 4. Final Summary ---
print("\n--- Cleanup Complete ---")
print(f"Predictions: {deleted_preds} deleted, {kept_preds} kept.")
print(f"Visuals:     {deleted_vis} deleted, {kept_vis} kept.")
if DRY_RUN:
    print("\nReminder: DRY_RUN was True. No files were actually deleted.")