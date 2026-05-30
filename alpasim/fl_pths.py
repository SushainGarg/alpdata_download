import pandas as pd

# Load the file
df = pd.read_csv("sim_scenes_2602.csv")

# Grab only the first few unique batch folder prefixes to stay under 325GB
# Extract the base folder paths (e.g., "sample_set/25.07_release/Batch0001")
df['base_batch'] = df['path'].apply(lambda x: "/".join(x.split('/')[:3]) if isinstance(x, str) else "")
unique_batches = sorted(df['base_batch'].unique())

# Pick just the first 2 or 3 batches (which roughly equate to ~150-250 GB)
print(len(unique_batches))
selected_batches = unique_batches[:3] 
filtered_paths = df[df['base_batch'].isin(selected_batches)]['path']

print(f"Total scenes selected: {len(filtered_paths)}")
print("Include patterns for download:")
for batch in selected_batches:
    print(f"{batch}/*")
