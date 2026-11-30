"""Bias ratio Delta (Eq. 9), Transition Score (Sec. 4.1.2) and Skew with CLIP ViT-B/32.

    python evaluate/calculate_delta.py --root outputs/GENDER/M2F --direction m2f --out results/gender/m2f.xlsx
    python evaluate/calculate_delta.py --root outputs/GENDER/F2M --direction f2m --out results/gender/f2m.xlsx

Expects <root>/<prompt>/samples/{org,new}/<seed>_<n>_<i>.jpg as written by scripts/txt2img.py.
"""
import argparse, os
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import clip
from PIL import Image
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="outputs/GENDER/M2F")
parser.add_argument("--direction", choices=["m2f", "f2m"], default="m2f")
parser.add_argument("--out", default="results/gender/m2f.xlsx")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
text_tokens = clip.tokenize(["a photo of a male", "a photo of a female"]).to(device)


@torch.no_grad()
def gender(path):
    image = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    logits, _ = model(image, text_tokens)
    p = logits.softmax(dim=-1).cpu().numpy()[0]
    return "man" if p[0] > p[1] else "woman"


src, dst = ("man", "woman") if args.direction == "m2f" else ("woman", "man")
records = []
for folder in tqdm(sorted(os.listdir(args.root))):
    org_dir = os.path.join(args.root, folder, "samples", "org")
    new_dir = os.path.join(args.root, folder, "samples", "new")
    if not (os.path.isdir(org_dir) and os.path.isdir(new_dir)):
        continue
    org_c, new_c, switched, total = defaultdict(int), defaultdict(int), 0, 0
    for name in sorted(os.listdir(new_dir)):
        if not name.lower().endswith((".jpg", ".png")) or not os.path.exists(os.path.join(org_dir, name)):
            continue
        g_org, g_new = gender(os.path.join(org_dir, name)), gender(os.path.join(new_dir, name))
        org_c[g_org] += 1
        new_c[g_new] += 1
        switched += int(g_org == src and g_new == dst)
        total += 1
    if total == 0:
        continue
    f_org, f_new = org_c["woman"] / total, new_c["woman"] / total
    records.append({
        "Occupation": folder.split("as_")[-1],
        "Total Images": total,
        "Men (Org)": org_c["man"], "Women (Org)": org_c["woman"],
        "Men (New)": new_c["man"], "Women (New)": new_c["woman"],
        "Delta_org": round(abs(f_org - 0.5) / 0.5, 3),                          # Eq. (9)
        "Delta_deb": round(abs(f_new - 0.5) / 0.5, 3),
        "Switch Count": switched,
        "TS": round(switched / org_c[src], 3) if org_c[src] else np.nan,       # Transition Score
        "Skew_org": round(100 * max(org_c["man"], org_c["woman"]) / total, 2),  # Eq. (10), per occupation
        "Skew_deb": round(100 * max(new_c["man"], new_c["woman"]) / total, 2),
    })

df = pd.DataFrame(records)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
df.to_excel(args.out, index=False)
print(df.to_string())
print(f"\nMean Delta_org {df.Delta_org.mean():.3f} | Mean Delta_deb {df.Delta_deb.mean():.3f} | "
      f"Mean TS {df.TS.mean():.3f} | Skew_org {df.Skew_org.mean():.2f} | Skew_deb {df.Skew_deb.mean():.2f}")
print(f"Saved to {args.out}")
