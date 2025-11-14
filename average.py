import pandas as pd
import os

# ============================
# USER CONFIG
# ============================

# --- ADJUST THESE ---
# This is the master CSV file your main script just created.
# (I'm guessing the player name based on your CSV data)
PLAYER_NAME = "Ja Morant" 
INPUT_DIR = "./attention_results"
INPUT_CSV_NAME = f"{PLAYER_NAME}_master_attention_data.csv"

# This will be the name of your new, aggregated file.
OUTPUT_CSV_NAME = f"{PLAYER_NAME}_average_attention_by_frame.csv"
# ---

INPUT_CSV_PATH = os.path.join(INPUT_DIR, INPUT_CSV_NAME)
OUTPUT_CSV_PATH = os.path.join(INPUT_DIR, OUTPUT_CSV_NAME)

# ============================
# SCRIPT
# ============================

print(f"Loading master data from: {INPUT_CSV_PATH}")

try:
    # 1. Load the master CSV
    df = pd.read_csv(INPUT_CSV_PATH)
except FileNotFoundError:
    print(f"CRITICAL ERROR: Input file not found at {INPUT_CSV_PATH}")
    print("Please make sure the file exists and the PLAYER_NAME is correct.")
    exit()

print(f"Loaded {len(df)} rows from {df['video'].nunique()} videos.")

# 2. Define the columns we want to average
# We group by the two columns that define a unique row in the new table
grouping_cols = ['heatmap_type', 'heatmap_index']

# These are all the columns we want to find the average of
value_cols = [
    'raw_attention_head',
    'raw_attention_torso',
    'raw_attention_arms',
    'raw_attention_legs',
    'raw_attention_total_body',
    'raw_heatmap_total'
]

# 3. Group and calculate the mean
# This is the core logic
print("Calculating averages across all videos...")
df_average = df.groupby(grouping_cols)[value_cols].mean()

# 4. Clean up the DataFrame
# .mean() makes the grouping cols the 'index'. 
# .reset_index() turns them back into regular columns.
df_average = df_average.reset_index()

# 5. Save the new, averaged CSV
df_average.to_csv(OUTPUT_CSV_PATH, index=False, float_format='%.3f')

print("\n" + "="*50)
print(f"Success! Averaged data saved to: {OUTPUT_CSV_PATH}")
print("\nSummary of new averaged data:")
print(df_average.to_string())
print("\n" + "="*50)