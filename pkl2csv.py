#!/usr/bin/env python3
# pkl2csv_dof.py
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

def load_pkl(path):
    # Try pickle first; fall back to joblib if available
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return obj
    except Exception:
        try:
            import joblib
            return joblib.load(path)
        except Exception as e:
            raise RuntimeError(f"Failed to load {path} as pickle or joblib: {e}")

def main():
    ap = argparse.ArgumentParser(
        description="Convert a pickle dump with key 'dof' to a CSV (frames × dofs)."
    )
    ap.add_argument("input_pkl", type=str, help="Path to input .pkl")
    ap.add_argument("output_csv", type=str, help="Path to output .csv")
    ap.add_argument("--no-time", action="store_true",
                    help="Do not include a 'time_s' column (default: include if fps available, else frame index).")
    ap.add_argument("--fps", type=float, default=None,
                    help="Override fps in the file (e.g., --fps 30).")
    ap.add_argument("--transpose", action="store_true",
                    help="Force transpose if your 'dof' is shaped (D, T) instead of (T, D).")
    ap.add_argument("--delimiter", default=",", help="CSV delimiter (default: ',').")
    args = ap.parse_args()

    data = load_pkl(args.input_pkl)
    # import ipdb; ipdb.set_trace()
    
    key_data = list(data.keys())[0]

    if isinstance(data, dict) and "dof" in data:
        d = data
    elif isinstance(data, dict) and key_data in data and isinstance(data[key_data], dict):
        d = data[key_data]
    else:
        raise KeyError(
            "Could not find 'dof' array. Expected a dict with key 'dof' or a dict containing 'data_dump' with key 'dof'."
        )
    
    print(f"key data:{d.keys()}\t {d['root_rot'].shape}.")


    pelvis_pos = np.asarray(d["root_trans_offset"]) # x,y,z
    
    pelvis_rot = np.asarray(d["root_rot"]) # qx,qy,qz,qw
    print(f"pelvis pos:{pelvis_pos.shape}\t rot:{pelvis_rot.shape}")

    col_names = ["X", "Y", "Z", "QX", "QY", "QZ", "QW"]  # root pos + rotation
    

    dof = np.asarray(d["dof"])
    if dof.ndim == 1:
        dof = dof[None, :]  # (1, D)

    # Decide orientation: default assume (T, D). Allow manual override.
    if args.transpose:
        dof = dof.T
    else:
        # Heuristic: if rows small and cols large, likely (D, T) -> transpose
        if dof.shape[0] <= 8 and dof.shape[1] >= 32:
            dof = dof.T

    T, D = dof.shape
    col_names.extend([f"dof_{i}" for i in range(D)])

    data_frame = np.hstack([pelvis_pos, pelvis_rot, dof])  # (T, 7+D)
    df = pd.DataFrame(data_frame, columns=col_names)

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, sep=args.delimiter, float_format="%.8f")

    print(f"Saved {T} frames × {D} dofs to {out_path}")

if __name__ == "__main__":
    main()
