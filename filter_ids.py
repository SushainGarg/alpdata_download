import pandas as pd
import os
import numpy as np

def get_valid_reasoning_ids(parquet_path="ood_reasoning.parquet"):
    """
    Extract clip IDs from the ood_reasoning.parquet file.
    
    Args:
        parquet_path: Path to the ood_reasoning.parquet file
        
    Returns:
        numpy array of valid clip IDs
    """
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")
    
    df = pd.read_parquet(parquet_path)
    # The clip_id is the index of the DataFrame
    return df.index.to_numpy()

def get_used_ids(txt_path):
    with open(txt_path, "r") as f:
        used_clips = np.array(list(line.strip() for line in f if line.strip()))
    return used_clips

def comp_and_filter(txt_path, par_path):
    reasoning_ids = get_valid_reasoning_ids(par_path)
    used_ids = get_used_ids(txt_path)
    useful = np.intersect1d(reasoning_ids , used_ids)
    with open("train_val_used_ids.txt", "w") as f:
        for clip_id in useful:
            f.write(f"{clip_id}\n")
if __name__ == '__main__':
    comp_and_filter("used_ids.txt" , "ood_reasoning.parquet")