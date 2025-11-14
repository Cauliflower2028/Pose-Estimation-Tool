import os
import json
import numpy as np
import pandas as pd
import cv2

# ============================
# USER CONFIG
# ============================
pose_json_path = "./output/predictions/002.json"
appearance_heatmaps_dir = "/fs/scratch/PAS3184/cam/cam_result_raw/app_visual/Austin Reaves/video_002/cam_activations"
silhouette_heatmaps_dir = "/fs/scratch/PAS3184/cam/cam_result_raw/mask_visual/Austin Reaves/video_002/cam_activations" 
appearance_frames_dir = "/fs/scratch/PAS3184/cam/cam_result_raw/app_visual/Austin Reaves/video_002/frames"

player_name = "Anthony Edwards"
video_name = "video_005"
output_dir = "./attention_results"
bbox_vis_dir = "./bbox_visualizations" 
os.makedirs(output_dir, exist_ok=True)
os.makedirs(bbox_vis_dir, exist_ok=True)

# COCO 17-keypoint indices
# 0: nose, 5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow, 
# 9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip,
# 13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle

LIMB_REGIONS = {
    'head': (0, 0),  # Special case: Box around nose (keypoint 0)
    'torso': ((5, 6), (11, 12)), # Special case: Polygon from l_shoulder, r_shoulder, l_hip, r_hip
    'l_upper_arm': (5, 7),  # l_shoulder -> l_elbow
    'l_lower_arm': (7, 9),  # l_elbow -> l_wrist
    'r_upper_arm': (6, 8),  # r_shoulder -> r_elbow
    'r_lower_arm': (8, 10), # r_elbow -> r_wrist
    'l_upper_leg': (11, 13),# l_hip -> l_knee
    'l_lower_leg': (13, 15),# l_knee -> l_ankle
    'r_upper_leg': (12, 14),# r_hip -> r_knee
    'r_lower_leg': (14, 16) # r_knee -> r_ankle
}

# --- ADJUST THESE ---
LIMB_THICKNESS = 20 
HEAD_BOX_SIZE = 40
TORSO_WIDTH_PADDING = 5
ARM_TORSO_TOLERANCE = 800
TORSO_MIN_WIDTH_THRESHOLD = 50
TORSO_SIDE_THICKNESS = 40
TORSO_LINE_TOP_OFFSET = 20

BBOX_COLORS = {
    'head': (0, 0, 255), # Red
    'torso': (0, 255, 255), # Yellow
    'arms': (0, 255, 0), # Green
    'legs': (255, 0, 0) # Blue
}

def detect_shot_angle(pose_data):
    """
    Analyzes the first frame using WRIST-TO-ANKLE relation to determine video angle.
    Returns:
    -1 for a RIGHT-ANGLE shot (move head box LEFT)
     1 for a LEFT-ANGLE shot (move head box RIGHT)
    """
    try:
        keypoints = pose_data[0]['instances'][0]['keypoints']
        
        left_wrist_x = keypoints[9][0]
        left_ankle_x = keypoints[15][0]

        if left_wrist_x > left_ankle_x:
            print("Angle Detector (Wrist/Ankle): Right-angle shot detected (moving head box LEFT).")
            return -1
        else:
            print("Angle Detector (Wrist/Ankle): Left-angle shot detected (moving head box RIGHT).")
            return 1
            
    except Exception as e:
        print(f"Angle Detector (Wrist/Ankle): Warning, could not detect angle: {e}. Defaulting to LEFT shift.")
        return -1

def get_limb_mask(shape, keypoints, p1_idx, p2_idx, thickness):
    """Returns a binary (0/1) mask for a single limb."""
    mask = np.zeros(shape, dtype=np.uint8)
    try:
        p1 = tuple(np.array(keypoints[p1_idx]).astype(int))
        p2 = tuple(np.array(keypoints[p2_idx]).astype(int))
    except IndexError:
        return mask
    cv2.line(mask, p1, p2, color=1, thickness=thickness)
    return mask

def get_head_mask(shape, keypoints, p_idx, size, angle_direction):
    """Returns a binary (0/1) mask for the head box."""
    mask = np.zeros(shape, dtype=np.uint8)
    try:
        x, y = keypoints[p_idx]
    except IndexError:
        return mask

    half_size = size // 2
    shift_magnitude = int(1.5 * half_size)
    total_x_shift = shift_magnitude * angle_direction

    center_x = int(x) + total_x_shift
    x_min = center_x - half_size
    x_max = center_x + half_size
    y_min = int(y) - half_size
    y_max = int(y) + half_size

    h, w = shape
    x_min, x_max = max(0, x_min), min(w, x_max)
    y_min, y_max = max(0, y_min), min(h, y_max)
    mask[y_min:y_max, x_min:x_max] = 1
    return mask

def get_torso_mask(shape, keypoints, p_indices):
    """
    Returns a binary (0/1) mask for the torso polygon.
    Fixes both "bow-tie" and "thin line" problems using a width check.
    """
    mask = np.zeros(shape, dtype=np.uint8)
    try:
        p_sh_l_orig = np.array(keypoints[p_indices[0][0]]).astype(int)
        p_sh_r_orig = np.array(keypoints[p_indices[0][1]]).astype(int)
        p_hip_l_orig = np.array(keypoints[p_indices[1][0]]).astype(int)
        p_hip_r_orig = np.array(keypoints[p_indices[1][1]]).astype(int)

        p_sh_l = (p_sh_l_orig[0] - TORSO_WIDTH_PADDING, p_sh_l_orig[1])
        p_hip_l = (p_hip_l_orig[0] - TORSO_WIDTH_PADDING, p_hip_l_orig[1])
        p_sh_r = (p_sh_r_orig[0] + TORSO_WIDTH_PADDING, p_sh_r_orig[1])
        p_hip_r = (p_hip_r_orig[0] + TORSO_WIDTH_PADDING, p_hip_r_orig[1])
        
    except IndexError:
        return mask

    all_torso_points = np.array([p_sh_l, p_sh_r, p_hip_r, p_hip_l], dtype=np.int32)
    hull = cv2.convexHull(all_torso_points)
    
    x, y, w, h = cv2.boundingRect(hull)
    
    if w < TORSO_MIN_WIDTH_THRESHOLD:
        print(f"    (Side view detected: torso width {w}px < {TORSO_MIN_WIDTH_THRESHOLD}px)")
        
        center_x = int(np.mean([p_sh_l[0], p_sh_r[0], p_hip_l[0], p_hip_r[0]]))
        avg_shoulder_y = int(np.mean([p_sh_l[1], p_sh_r[1]]))
        avg_hip_y = int(np.mean([p_hip_l[1], p_hip_r[1]]))
        
        top_y_with_offset = avg_shoulder_y + TORSO_LINE_TOP_OFFSET
        
        cv2.line(mask, (center_x, top_y_with_offset), (center_x, avg_hip_y), color=1, thickness=TORSO_SIDE_THICKNESS)
        
    else:
        cv2.fillPoly(mask, [hull], color=1)

    return mask

def visualize_masks_and_limbs(frame_img, output_path, frame_idx, head_mask, torso_mask, arm_mask, leg_mask):
    vis_img = frame_img.copy()
    overlay = np.zeros_like(vis_img, dtype=np.uint8)

    overlay[head_mask == 1] = BBOX_COLORS['head']
    overlay[torso_mask == 1] = BBOX_COLORS['torso']
    overlay[arm_mask == 1] = BBOX_COLORS['arms']
    overlay[leg_mask == 1] = BBOX_COLORS['legs']

    alpha = 1.0
    combined_img = cv2.addWeighted(vis_img, 1.0, overlay, alpha, 0)
    cv2.imwrite(output_path, combined_img)

def process_video_heatmaps(heatmaps_dir, heatmap_type_name, pose_data, frame_files, angle_direction, save_visualizations=False):
    """
    Processes all heatmaps for one video and returns a list of raw scores.
    """
    print(f"\nProcessing {heatmap_type_name} heatmaps from: {heatmaps_dir}")
    total_pose_frames = len(pose_data)
    if total_pose_frames == 0:
        print("Error: Pose data is empty. Cannot proceed.")
        return []
        
    num_heatmaps = 16
    sampled_indices = np.linspace(0, max(total_pose_frames - 1, 0), num=num_heatmaps).astype(int)
    print(f"Total pose frames: {total_pose_frames}. Sampled {num_heatmaps} indices: {sampled_indices}")
    heatmap_files = sorted([f for f in os.listdir(heatmaps_dir) if f.endswith('_cam.npy')])
    print(f"Found {len(heatmap_files)} heatmap files.")

    if save_visualizations and len(heatmap_files) != len(frame_files):
        print(f"WARNING: Mismatch! Found {len(heatmap_files)} heatmaps but {len(frame_files)} frames.")
        print(f"         Will only process {min(len(heatmap_files), len(frame_files))} items.")
        
    video_results = []
    
    num_to_process = min(len(heatmap_files), num_heatmaps)
    if save_visualizations:
        num_to_process = min(num_to_process, len(frame_files))
        
    for i in range(num_to_process):
        heatmap_file = heatmap_files[i]
        heatmap_path = os.path.join(heatmaps_dir, heatmap_file)
        heatmap = np.load(heatmap_path)
        if heatmap is None:
            print(f"    Error: Could not load heatmap {heatmap_file}. Skipping.")
            continue
        
        heatmap_shape = heatmap.shape
        
        pose_list_idx = sampled_indices[i]
        try:
            pose_frame = pose_data[pose_list_idx]
            keypoints = pose_frame['instances'][0]['keypoints']
            frame_id_for_csv = i
            head_x = keypoints[0][0]
        except (IndexError, KeyError, TypeError):
            print(f"    Error or No instances/keypoints in pose data for index {pose_list_idx}, skipping.")
            continue
            
        frame_img = None 
        if save_visualizations:
            frame_file = frame_files[i] 
            frame_img_path = os.path.join(appearance_frames_dir, frame_file)
            frame_img = cv2.imread(frame_img_path)
            if frame_img is None:
                print(f"    Warning: Could not load frame image {frame_file} for visualization.")
            print(f"  Mapping: Heatmap {i} ('{heatmap_file}') -> Pose {pose_list_idx} -> Frame {i} ('{frame_file}')")
        else:
             print(f"  Mapping: Heatmap {i} ('{heatmap_file}') -> Pose {pose_list_idx} (Data only)")

        head_mask = get_head_mask(heatmap_shape, keypoints, 0, HEAD_BOX_SIZE, angle_direction)
        torso_mask = get_torso_mask(heatmap_shape, keypoints, LIMB_REGIONS['torso'])
        
        l_lower_arm_mask = get_limb_mask(heatmap_shape, keypoints, 7, 9, LIMB_THICKNESS)
        r_lower_arm_mask = get_limb_mask(heatmap_shape, keypoints, 8, 10, LIMB_THICKNESS)
        l_upper_arm_mask = get_limb_mask(heatmap_shape, keypoints, 5, 7, LIMB_THICKNESS)
        r_upper_arm_mask = get_limb_mask(heatmap_shape, keypoints, 6, 8, LIMB_THICKNESS)

        l_upper_leg_mask = get_limb_mask(heatmap_shape, keypoints, 11, 13, LIMB_THICKNESS)
        l_lower_leg_mask = get_limb_mask(heatmap_shape, keypoints, 13, 15, LIMB_THICKNESS)
        r_upper_leg_mask = get_limb_mask(heatmap_shape, keypoints, 12, 14, LIMB_THICKNESS)
        r_lower_leg_mask = get_limb_mask(heatmap_shape, keypoints, 14, 16, LIMB_THICKNESS)
        
        arm_parts = {
            'l_upper': (l_upper_arm_mask, 5, 7),
            'l_lower': (l_lower_arm_mask, 7, 9),
            'r_upper': (r_upper_arm_mask, 6, 8),
            'r_lower': (r_lower_arm_mask, 8, 10)
        }
        valid_arm_masks = [] 

        for name, (arm_mask, kp1_idx, kp2_idx) in arm_parts.items():
            overlap_pixels = np.sum((arm_mask & torso_mask) == 1)
            if overlap_pixels > ARM_TORSO_TOLERANCE:
                print(f"    Frame {i}: {name} arm overlaps torso by {overlap_pixels}px (>{ARM_TORSO_TOLERANCE}), ignoring.")
                continue
            try:
                kp1_x = keypoints[kp1_idx][0]
                kp2_x = keypoints[kp2_idx][0]
                
                if angle_direction == -1 and name == 'l_upper':
                    if (kp1_x + kp2_x) / 2 < head_x: 
                        print(f"    Frame {i}: {name} arm is left of head on right-angle shot, ignoring.")
                        continue

                elif angle_direction == 1 and name == 'r_upper':
                    if (kp1_x + kp2_x) / 2 > head_x: 
                        print(f"    Frame {i}: {name} arm is right of head on left-angle shot, ignoring.")
                        continue
            
            except IndexError:
                 print(f"    Frame {i}: Keypoints missing for {name} head-overlap check, skipping check.")
            
            if overlap_pixels > 0:
                 print(f"    Frame {i}: {name} arm overlaps torso by {overlap_pixels}px (within tolerance), KEEPING.")
            
            valid_arm_masks.append(arm_mask)

        if valid_arm_masks:
            total_arm_mask = np.add.reduce(valid_arm_masks)
            np.clip(total_arm_mask, 0, 1, out=total_arm_mask)
        else:
            total_arm_mask = np.zeros(heatmap_shape, dtype=np.uint8)
        total_leg_mask = l_upper_leg_mask + l_lower_leg_mask + r_upper_leg_mask + r_lower_leg_mask
        np.clip(total_leg_mask, 0, 1, out=total_leg_mask)

        torso_mask[total_arm_mask == 1] = 0
        
        total_leg_mask[torso_mask == 1] = 0
        total_leg_mask[total_arm_mask == 1] = 0
        
        head_mask[torso_mask == 1] = 0
        head_mask[total_arm_mask == 1] = 0
        head_mask[total_leg_mask == 1] = 0

        raw_scores = {}
        raw_scores['head'] = np.sum(heatmap[head_mask == 1])
        raw_scores['arms'] = np.sum(heatmap[total_arm_mask == 1])
        raw_scores['torso'] = np.sum(heatmap[torso_mask == 1])
        raw_scores['legs'] = np.sum(heatmap[total_leg_mask == 1])
        
        row_data = {
            'player': player_name,
            'video': video_name,
            'heatmap_type': heatmap_type_name,
            'heatmap_index': i,
            'raw_attention_head': raw_scores['head'],
            'raw_attention_torso': raw_scores['torso'],
            'raw_attention_arms': raw_scores['arms'],
            'raw_attention_legs': raw_scores['legs'],
            'raw_attention_total_body': raw_scores['head'] + raw_scores['torso'] + raw_scores['arms'] + raw_scores['legs'],
            'raw_heatmap_total': heatmap.sum()
        }
        video_results.append(row_data)

        if save_visualizations and frame_img is not None:
            vis_output_path = os.path.join(bbox_vis_dir, f"{heatmap_type_name}_heatmap_{i:02d}.png")
            visualize_masks_and_limbs(frame_img, vis_output_path, frame_id_for_csv,
                                      head_mask, torso_mask, total_arm_mask, total_leg_mask)
            print(f"    Saved mask visualization: {vis_output_path}")
        elif save_visualizations and frame_img is None:
            print(f"    Skipping mask visualization (frame not loaded).")

    return video_results

# ============================
# MAIN SCRIPT EXECUTION
# ============================

print("="*50)
print(f"Starting attention processing for {player_name} - {video_name}")
print(f"Pose JSON: {pose_json_path}")
print("="*50)

try:
    with open(pose_json_path, 'r') as f:
        pose_data = json.load(f)
except FileNotFoundError:
    print(f"CRITICAL ERROR: Pose JSON file not found at {pose_json_path}")
    exit()
except json.JSONDecodeError:
    print(f"CRITICAL ERROR: Could not decode JSON from {pose_json_path}. Is it empty or corrupt?")
    exit()

try:
    frame_files = sorted([f for f in os.listdir(appearance_frames_dir) if f.endswith(('.jpg', '.png'))])
    if not frame_files:
        print(f"CRITICAL ERROR: No frame files (.jpg, .png) found in {appearance_frames_dir}")
        exit()
    print(f"Found {len(frame_files)} visualization frames in {appearance_frames_dir}")
except FileNotFoundError:
    print(f"CRITICAL ERROR: Appearance frames directory not found at {appearance_frames_dir}")
    exit()

angle_direction = detect_shot_angle(pose_data)

all_results = []

try:
    app_results = process_video_heatmaps(appearance_heatmaps_dir, "appearance", 
                                         pose_data, frame_files, 
                                         angle_direction,
                                         save_visualizations=True)
    all_results.extend(app_results)
except FileNotFoundError:
    print(f"\nWARNING: Appearance heatmaps directory not found. Skipping.")
    print(f"Checked path: {appearance_activaions_dir}")
except Exception as e:
    print(f"\nCRITICAL ERROR processing appearance heatmaps: {e}")

try:
    sil_results = process_video_heatmaps(silhouette_heatmaps_dir, "silhouette", 
                                         pose_data, [], 
                                         angle_direction,
                                         save_visualizations=False)
    all_results.extend(sil_results)
except FileNotFoundError:
    print(f"\nWARNING: Silhouette heatmaps directory not found. Skipping.")
    print(f"Checked path: {silhouette_heatmaps_dir}")
except Exception as e:
    print(f"\nCRITICAL ERROR processing silhouette heatmaps: {e}")

if not all_results:
    print("\nNo results were generated. CSV file will not be created.")
else:
    df = pd.DataFrame(all_results)
    output_path = os.path.join(output_dir, f"{player_name}_{video_name}_raw_attention.csv")
    df.to_csv(output_path, index=False, float_format='%.3f')

    print("\n" + "="*50)
    print(f"\nProcessing complete. Raw attention scores saved to: {output_path}")
    print(f"Mask visualizations saved to: {bbox_vis_dir}/")
    print("\nSummary (first 5 rows):")
    print(df.head().to_string())
    print("\nSummary (last 5 rows):")
    print(df.tail().to_string())
    print("\n" + "="*50)