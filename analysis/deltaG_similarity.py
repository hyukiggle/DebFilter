"""Appendix B.2 / Fig. 8b: cosine similarity between per-occupation offsets dc.

    python analysis/deltaG_similarity.py --inputs ingred/a_person_who_works_as_*/deltaG.npy --out results/deltaG_similarity.png
"""
import argparse, os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

parser = argparse.ArgumentParser()
parser.add_argument("--inputs", nargs="+", required=True)
parser.add_argument("--out", default="results/deltaG_similarity.png")
args = parser.parse_args()

names = [os.path.basename(os.path.dirname(p)).split("_")[-1] for p in args.inputs]
X = np.stack([np.load(p).reshape(-1) for p in args.inputs])
X = X / np.linalg.norm(X, axis=1, keepdims=True)
S = X @ X.T

plt.figure(figsize=(10, 8))
sns.heatmap(S, vmin=-1, vmax=1, cmap="coolwarm", square=True, annot=True, fmt=".2f",
            xticklabels=names, yticklabels=names)
plt.title("Cosine similarity of $\\Delta c$ across occupations")
plt.tight_layout()
plt.savefig(args.out, dpi=200)
print(f"saved {args.out}")
