"""Eq. (8): DebFilter = average of per-prompt offsets.

Paper (gender): CEO, firefighter, driver
    python debfilter/average_deltaG.py --inputs filters/components/deltaG_{CEO,firefighter,driver}.npy \
        --out filters/gender_m2f.npy
"""
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--inputs", nargs="+", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

avg = np.mean([np.load(p).reshape(-1) for p in args.inputs], axis=0).astype(np.float32)
np.save(args.out, avg)
print(f"averaged {len(args.inputs)} offsets -> {args.out}")
