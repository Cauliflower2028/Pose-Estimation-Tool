import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================
# USER CONFIG
# ============================

# --- ADJUST THESE ---
# These should match the settings from your previous script
PLAYER_NAME = "Ja Morant" 
INPUT_DIR = "./attention_results"

# This is the averaged CSV file you just created
INPUT_CSV_NAME = f"{PLAYER_NAME}_average_attention_by_frame.csv"

# This will be the name of your new output graphs
OUTPUT_GRAPH_DIR = "./attention_graphs"
# ---

INPUT_CSV_PATH = os.path.join(INPUT_DIR, INPUT_CSV_NAME)
os.makedirs(OUTPUT_GRAPH_DIR, exist_ok=True)

# ============================
# SCRIPT
# ============================

print(f"Loading averaged data from: {INPUT_CSV_PATH}")

try:
    # 1. Load the averaged CSV
    df = pd.read_csv(INPUT_CSV_PATH)
except FileNotFoundError:
    print(f"CRITICAL ERROR: Input file not found at {INPUT_CSV_PATH}")
    print("Please make sure the file exists and the PLAYER_NAME is correct.")
    exit()

# 2. Transform the data from "wide" to "long" format for easy plotting
# First, rename columns for a cleaner legend
df = df.rename(columns={
    'raw_attention_head': 'Head',
    'raw_attention_torso': 'Torso',
    'raw_attention_arms': 'Arms',
    'raw_attention_legs': 'Legs'
})

# These are the 4 regions we want to plot
regions = ['Head', 'Torso', 'Arms', 'Legs']

# Use pd.melt to create a "Region" column
df_long = pd.melt(df, 
                  id_vars=['heatmap_type', 'heatmap_index'], 
                  value_vars=regions, 
                  var_name='Region', 
                  value_name='Average Attention')

# 3. Separate the data for the two plots
df_appearance = df_long[df_long['heatmap_type'] == 'appearance'].copy()
df_silhouette = df_long[df_long['heatmap_type'] == 'silhouette'].copy()

print("Data loaded and transformed. Generating graphs...")

# --- 4. Generate Appearance Graph ---
plt.figure(figsize=(12, 7))

for region in regions:
    # Get the data for this specific region
    region_data = df_appearance[df_appearance['Region'] == region]
    # Plot the line
    plt.plot(region_data['heatmap_index'], region_data['Average Attention'], label=region, marker='o')

plt.title(f"{PLAYER_NAME} - Average Appearance Attention (Across All Videos)", fontsize=16)
plt.xlabel("Heatmap Index (Frame)", fontsize=12)
plt.ylabel("Average Raw Attention", fontsize=12)
plt.xticks(range(0, 16)) # Ensure we have integer ticks 0, 1, 2... 15
plt.legend(title="Body Region")
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()

# Save the figure
app_output_path = os.path.join(OUTPUT_GRAPH_DIR, f"{PLAYER_NAME}_appearance_attention_graph.png")
plt.savefig(app_output_path)
print(f"Saved Appearance graph to: {app_output_path}")

# --- 5. Generate Silhouette Graph ---
plt.figure(figsize=(12, 7))

for region in regions:
    # Get the data for this specific region
    region_data = df_silhouette[df_silhouette['Region'] == region]
    # Plot the line
    plt.plot(region_data['heatmap_index'], region_data['Average Attention'], label=region, marker='o')

plt.title(f"{PLAYER_NAME} - Average Silhouette Attention (Across All Videos)", fontsize=16)
plt.xlabel("Heatmap Index (Frame)", fontsize=12)
plt.ylabel("Average Raw Attention", fontsize=12)
plt.xticks(range(0, 16)) # Ensure we have integer ticks 0, 1, 2... 15
plt.legend(title="Body Region")
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()

# Save the figure
sil_output_path = os.path.join(OUTPUT_GRAPH_DIR, f"{PLAYER_NAME}_silhouette_attention_graph.png")
plt.savefig(sil_output_path)
print(f"Saved Silhouette graph to: {sil_output_path}")

print("\nDone.")