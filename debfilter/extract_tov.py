"""Dump the value projections W_v^l of the 16 cross-attention layers (Table 4).

    python debfilter/extract_tov.py --ckpt checkpoints/sdv2-1.ckpt --out delta/toV

Produces toV_{0..15}.npy with shapes (heads*64, 1024), in U-Net forward order.
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default="checkpoints/sdv2-1.ckpt")
parser.add_argument("--out", default="delta/toV")
args = parser.parse_args()

sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
prefix = "model.diffusion_model."
blocks = ([f"input_blocks.{i}" for i in range(12)] + ["middle_block"] +
          [f"output_blocks.{i}" for i in range(12)])
keys = []
for b in blocks:
    k = f"{prefix}{b}.1.transformer_blocks.0.attn2.to_v.weight"
    if k in sd:
        keys.append(k)
assert len(keys) == 16, len(keys)

os.makedirs(args.out, exist_ok=True)
for i, k in enumerate(keys):
    w = sd[k].float().numpy()
    np.save(os.path.join(args.out, f"toV_{i}.npy"), w)
    print(f"CA {i + 1:2d}: {k.replace(prefix, '')} {w.shape}")
