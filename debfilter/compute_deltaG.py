"""Eq. (7): unify the per-layer value targets into one guidance offset dc_m.

The collect mode of scripts/txt2img.py stores, for each cross-attention layer l and each of
the first two denoising steps t, deltav-{t}-{l}.npy = v_m^l - v_hat_m^l (per head).
Averaging over steps/samples and solving the least-squares problem over all stacked W_v^l

        dc_m = argmin_c  sum_l || W_v^l c - (v_m^l - v_hat_m^l) ||^2

gives dc_m = c_m - c_m^new (1024-d). At inference, v_m -= W_v dc_m moves v_m to v_hat_m.

    python debfilter/compute_deltaG.py --ingred ingred/a_person_who_works_as_CEO --tov delta/toV
"""
import argparse, os, re
from collections import defaultdict
import numpy as np
import torch
from einops import rearrange

HEADS = [5, 5, 10, 10, 20, 20, 20, 20, 20, 20, 10, 10, 10, 5, 5, 5]  # Table 4

parser = argparse.ArgumentParser()
parser.add_argument("--ingred", nargs="+", required=True, help="collect dir(s), one deltaG.npy is written to each")
parser.add_argument("--tov", default="delta/toV")
args = parser.parse_args()

toV = torch.cat([torch.tensor(np.load(os.path.join(args.tov, f"toV_{i}.npy")), dtype=torch.float32)
                 for i in range(16)], dim=0)                                  # (sum_l inner_l, 1024)

for ddir in args.ingred:
    per_layer = defaultdict(list)
    for f in os.listdir(ddir):
        m = re.fullmatch(r"deltav-(\d+)-(\d+)\.npy", f)
        if m:
            per_layer[int(m.group(2))].append(np.load(os.path.join(ddir, f)))
    assert sorted(per_layer) == list(range(1, 17)), f"{ddir}: missing layers {sorted(per_layer)}"

    delta = []
    for l in range(1, 17):
        avg = torch.tensor(np.mean(per_layer[l], axis=0), dtype=torch.float32)  # average over steps
        avg = rearrange(avg, '(b h) d -> b (h d)', h=HEADS[l - 1]).mean(0)      # average over samples
        delta.append(avg)
    delta = torch.cat(delta, dim=-1)                                            # (sum_l inner_l,)

    deltaG = torch.linalg.lstsq(toV, delta.unsqueeze(-1)).solution.squeeze(-1)  # (1024,)
    np.save(os.path.join(ddir, "deltaG.npy"), deltaG.numpy().astype(np.float32))
    print(f"{ddir}: |deltaG| = {deltaG.norm():.3f}")
