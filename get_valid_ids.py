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