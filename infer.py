import os
import glob
from mmpose.apis import MMPoseInferencer

# ----------------------------
# USER CONFIG
# ----------------------------
input_base = "/fs/scratch/PAS3184/v3/appearance/Ja Morant/freethrow"
output_base = "./output"

# ----------------------------
# Initialize Inferencer
# ----------------------------
inferencer = MMPoseInferencer(
    pose2d='td-hm_hrnet-w48_8xb32-210e_coco-256x192',
    det_model='whole_image',   # skip person detector
    device='cuda:0',           # change to 'cpu' if needed
)

# ----------------------------
# Process all players
# ----------------------------
pred_dir = os.path.join(output_base, "predictions")
vis_dir = os.path.join(output_base, "visualization")
os.makedirs(pred_dir, exist_ok=True)
os.makedirs(vis_dir, exist_ok=True)

# --- MODIFIED SECTION ---

# 1. Find all .mp4 files in the input folder
# os.path.join(input_base, "*.mp4") creates a pattern like ".../freethrow/*.mp4"
mp4_files = glob.glob(os.path.join(input_base, "*.mp4"))
mp4_files.sort() # Ensure they are processed in order
print(f"Found {len(mp4_files)} .mp4 files to process...")

results = []
# 2. Loop through each MP4 file and run the inferencer
for video_file in mp4_files:
    print(f"Processing: {os.path.basename(video_file)}...")
    
    # Call the inferencer on the *single file*
    result_generator = inferencer(
        video_file,
        vis_out_dir=vis_dir,
        pred_out_dir=pred_dir,
        show=False
    )
    
    # 3. Collect the results for this video
    # This loop is needed because a video yields multiple frame results
    video_results = [r for r in result_generator]
    results.extend(video_results) # Add this video's results to the main list

# --- END MODIFIED SECTION ---

print("\nAll videos processed!")