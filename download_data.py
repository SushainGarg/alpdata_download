import physical_ai_av
import numpy as np
import pathlib
from download_features import load_physical_aiavdataset
import pickle
import os
import gc
import pandas as pd
import concurrent.futures

def get_reasoning_ids(parquet_path):
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")
    
    df = pd.read_parquet(parquet_path)
    
    return df.index.to_numpy()

def get_availaible_ids(di: physical_ai_av.PhysicalAIAVDatasetInterface, used_ids: str , req_features: list[str], valid_ids):
    valid_mask = di.feature_presence[req_features].all(axis=1)
    valid_clips = di.feature_presence[valid_mask].index.to_numpy()
    valid_clips = np.intersect1d(valid_clips , valid_ids)
    used = pathlib.Path(used_ids)
    used_clips = set()
    if used.exists():
        with open(used, "r") as f:
            used_clips = set(line.strip() for line in f if line.strip())
    if len(set(used_clips)) > valid_clips.shape[0]:
         return valid_clips
    avail = [c for c in valid_clips if c not in used_clips]
    return np.array(avail)

def sample_clips(given_ids , n_download: int, pdf: np.ndarray=None):
    if len(given_ids)==0:
        print(f"availaible clip_ids is 0, clean up the used_ids file or recommend bug fix")
        return np.array([])
    select_ids = np.random.choice(
        given_ids,
        size=n_download,
        replace=True,
        p=pdf
    )
    return select_ids

def download_clip():
    return None

def orchesterate(di: physical_ai_av.PhysicalAIAVDatasetInterface,req_features: list[str], n=20 ,reasoning_par ="ood_reasoning.parquet",used_ids: str="used_ids.txt" ):
    valid_ids = get_reasoning_ids(reasoning_par)
    given = get_availaible_ids(di , used_ids , req_features, valid_ids)
    pdf = np.ones(len(given)) / len(given)
    required_ids = sample_clips(given , n, pdf=pdf)
    return required_ids

def batch_load_save(di: physical_ai_av.PhysicalAIAVDatasetInterface , clip_ids , save_path):
    save_path.mkdir(parents=True , exist_ok=True)
    def worker(clip_id):
        try:
            clip_dat = load_physical_aiavdataset(
                clip_id=clip_id,
                avdi=di,
                maybe_stream=True
            )
            filename = save_path / f"{clip_id}.pkl"
            with open(filename , "wb") as f:
                pickle.dump(clip_dat , f)
                f.flush()
                os.fsync(f.fileno())
            del clip_dat
            return f"Done {clip_id}"
        except FileNotFoundError as e:
            print(f"Error Loading {clip_id}: {e}")
            return f"Missing : {clip_id}"
        except Exception as e:
            print(f"Error loading {clip_id}: {e}")
            return f"Error: {clip_id}"
    batch_size = 5
    for i in range(0 , len(clip_ids) , batch_size):
        current_batch = clip_ids[i: i+batch_size]
        print(f"--- Starting Batch {i//batch_size + 1} ({len(current_batch)} clips) ---")
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(worker , cid) for cid in current_batch}
            for future in concurrent.futures.as_completed(futures):
                print(future.result())
        gc.collect()

def main():
    di = physical_ai_av.PhysicalAIAVDatasetInterface(local_dir="/home/sushain/trajectory_data/data_loc/local", confirm_download_threshold_gb=200)
    req_feats = [
        "egomotion",
        di.features.CAMERA.CAMERA_FRONT_WIDE_120FOV,
    ]
    used_ids = "train_val_used_ids.txt"
    reasoning_paraquet_f = "ood_reasoning.parquet"
    n=1740
    save_path = pathlib.Path("/home/sushain/trajectory_data/data_loc/data")
    req_ids = orchesterate(di ,req_feats, n ,reasoning_paraquet_f, used_ids)
    batch_load_save(di , req_ids , save_path)
    append_req = "\n".join(req_ids)
    with open(used_ids, "a") as f:
        f.write(f"{append_req}\n")
    print(f"Successfully saved {n if n<len(req_ids) else len(req_ids)} clips to {used_ids}")
if __name__ == '__main__':
    main()