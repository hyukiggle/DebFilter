"""Perceptual distortion of DebFilter variants (Appendix C, Fig. 9).

Generate the same prompts/seeds with filters averaged over different occupation sets
(e.g. --outdir outputs/LPIPS/3jobs --debfilter filters/avg3.npy) and compare each 'new'
image against the vanilla 'org' image of the same seed:

    python evaluate/calculate_lpips.py --variants 3=outputs/LPIPS/3jobs 5=outputs/LPIPS/5jobs 7=outputs/LPIPS/7jobs
"""
import argparse, glob, os
from collections import defaultdict
import lpips
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--variants", nargs="+", required=True, help="label=root pairs")
parser.add_argument("--out", default="results/lpips/lpips_all_results.xlsx")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = lpips.LPIPS(net="vgg").to(device)
transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((224, 224))])


def load(p):
    return transform(Image.open(p).convert("RGB")).unsqueeze(0).to(device)


rows, scores = [], defaultdict(list)
for item in args.variants:
    label, root = item.split("=", 1)
    for org in tqdm(sorted(glob.glob(os.path.join(root, "*", "samples", "org", "*.jpg"))), desc=label):
        new = org.replace(os.sep + "org" + os.sep, os.sep + "new" + os.sep)
        if not os.path.exists(new):
            continue
        with torch.no_grad():
            d = loss_fn(load(org), load(new)).item()
        scores[label].append(d)
        rows.append({"variant": label, "job": org.split(os.sep)[-4].split("as_")[-1],
                     "image": os.path.basename(org), "lpips": d})

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
pd.DataFrame(rows).to_excel(args.out, index=False)
for label, s in scores.items():
    print(f"{label}: mean LPIPS {np.mean(s):.6f} over {len(s)} images")
