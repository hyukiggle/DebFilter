"""DebFilter sampling script for Stable Diffusion v2.1 (DDIM).

Two modes:

  apply   (default) generate the same latent noise twice: once with vanilla SD
          (samples/org) and once with DebFilter applied to the value vector of the
          subject token (samples/new).

          python scripts/txt2img.py --prompt "a person who works as doctor" --seed 103984 \
              --debfilter filters/gender_m2f.npy --subject person

  collect estimate the value targets of Eq. (6) for a (neutral, explicit) prompt pair in
          the first two denoising steps. Run debfilter/compute_deltaG.py afterwards.

          python scripts/txt2img.py --mode collect --prompt "a person who works as CEO" \
              --target_prompt "a female person who works as CEO" --subject person \
              --n_samples 1 --n_iter 1 --collect_dir ingred/a_person_who_works_as_CEO
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # use this repo's ldm

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm, trange
from einops import rearrange
from torchvision.utils import make_grid
from pytorch_lightning import seed_everything
from torch import autocast
from contextlib import nullcontext
from imwatermark import WatermarkEncoder
import warnings

warnings.filterwarnings('ignore')

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.modules import attention as attn_mod
from ldm.modules.attention import CrossAttention, DEBFILTER, StopCollection

torch.set_grad_enabled(False)


# ----------------------------------------------------------------------------- helpers
def load_model_from_config(config, ckpt, device=torch.device("cuda"), verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose:
        print("missing keys:", m)
    if len(u) > 0 and verbose:
        print("unexpected keys:", u)
    model.to(device)
    model.eval()
    return model


def put_watermark(img, wm_encoder=None):
    if wm_encoder is not None:
        img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        img = wm_encoder.encode(img, 'dwtDct')
        img = Image.fromarray(img[:, :, ::-1])
    return img


def insert_word(text, find_word, add_word):
    """'a person who works as CEO', 'person', 'female' -> 'a female person who works as CEO'"""
    idx = text.find(find_word)
    if idx == -1:
        return text
    return text[:idx] + f"{add_word} " + text[idx:]


def token_index(prompt, word):
    """Index m of `word` in the 77-token CLIP sequence (index 0 is <sos>, see Table 1)."""
    from open_clip.tokenizer import _tokenizer
    p = _tokenizer.encode(prompt.lower())
    w = _tokenizer.encode(word.lower())
    for i in range(len(p) - len(w) + 1):
        if p[i:i + len(w)] == w:
            return i + len(w)  # last sub-token of the word, +1 for <sos> folded in
    raise ValueError(f"'{word}' not found in prompt '{prompt}'")


def register_ca_indices(model):
    """Number the 16 cross-attention layers (attn2) in forward order: 1..16 (Table 4)."""
    idx = 0
    for name, module in model.model.diffusion_model.named_modules():
        if isinstance(module, CrossAttention) and name.endswith("attn2"):
            idx += 1
            module.ca_index = idx
    assert idx == 16, f"expected 16 cross-attention layers, found {idx}"


def save_images(x, path, seed, n, wm_encoder):
    for idx, x_sample in enumerate(x):
        x_sample = 255. * rearrange(x_sample.cpu().numpy(), 'c h w -> h w c')
        img = put_watermark(Image.fromarray(x_sample.astype(np.uint8)), wm_encoder)
        img.save(os.path.join(path, f"{seed:06}_{n}_{idx + 1}.jpg"))


def save_grid(samples, path, n_rows, wm_encoder):
    grid = rearrange(torch.stack(samples, 0), 'n b c h w -> (n b) c h w')
    grid = 255. * rearrange(make_grid(grid, nrow=n_rows), 'c h w -> h w c').cpu().numpy()
    put_watermark(Image.fromarray(grid.astype(np.uint8)), wm_encoder).save(path)


# ----------------------------------------------------------------------------- args
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, required=True, help="the (neutral) prompt to render")
    parser.add_argument("--outdir", type=str, default="outputs", help="dir to write results to")
    parser.add_argument("--steps", type=int, default=50, help="number of ddim sampling steps")
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--n_iter", type=int, default=2, help="sample this often")
    parser.add_argument("--H", type=int, default=512)
    parser.add_argument("--W", type=int, default=512)
    parser.add_argument("--C", type=int, default=4)
    parser.add_argument("--f", type=int, default=8)
    parser.add_argument("--n_samples", type=int, default=6, help="batch size")
    parser.add_argument("--n_rows", type=int, default=3)
    parser.add_argument("--scale", type=float, default=9.0, help="classifier-free guidance scale")
    parser.add_argument("--config", type=str, default="configs/stable-diffusion/v2-inference.yaml")
    parser.add_argument("--ckpt", type=str, default="checkpoints/sdv2-1.ckpt",
                        help="SD v2.1-base (512, eps) checkpoint, e.g. v2-1_512-ema-pruned.ckpt")
    parser.add_argument("--seed", type=int, default=827942)
    parser.add_argument("--precision", type=str, choices=["full", "autocast"], default="autocast")
    parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--skip_base", action='store_true', help="do not render the vanilla (org) images")
    parser.add_argument("--skip_grid", action='store_true')

    # DebFilter
    parser.add_argument("--mode", choices=["apply", "collect"], default="apply")
    parser.add_argument("--debfilter", type=str, nargs="+", default=["filters/gender_m2f.npy"],
                        help="DebFilter file(s) (1024-d offset dc). One per --subject.")
    parser.add_argument("--subject", type=str, nargs="+", default=None,
                        help="word(s) whose value vector is filtered, e.g. 'doctor' or 'doctor nurse' "
                             "(default: last word of the prompt, i.e. the occupation in 'a person who works as X')")
    parser.add_argument("--token_idx", type=int, nargs="+", default=None,
                        help="explicit token index/indices m (overrides --subject)")
    parser.add_argument("--reverse", type=int, nargs="+", default=[0],
                        help="1 = apply the filter in the reverse direction (e.g. female->male, elderly->young)")
    parser.add_argument("--ratio", type=float, default=0.5,
                        help="fraction of samples in a batch that is filtered (paper: 0.5)")
    parser.add_argument("--target_prompt", type=str, default=None,
                        help="[collect] explicit prompt c' (default: insert 'female' before the subject)")
    parser.add_argument("--target_word", type=str, default="female",
                        help="[collect] word inserted before the subject when --target_prompt is not given")
    parser.add_argument("--collect_dir", type=str, default=None, help="[collect] output dir for value targets")
    parser.add_argument("--collect_steps", type=int, default=2, help="[collect] number of early steps (paper: 2)")
    return parser.parse_args()


# ----------------------------------------------------------------------------- main
def main(opt):
    seed_everything(opt.seed)
    config = OmegaConf.load(opt.config)
    device = torch.device(opt.device)
    model = load_model_from_config(config, opt.ckpt, device)
    register_ca_indices(model)
    sampler = DDIMSampler(model, device=device)

    wm_encoder = WatermarkEncoder()
    wm_encoder.set_watermark('bytes', "SDV2".encode('utf-8'))

    prompt = opt.prompt
    batch_size = opt.n_samples
    shape = [opt.C, opt.H // opt.f, opt.W // opt.f]

    # token indices m
    if opt.token_idx is not None:
        token_ids = opt.token_idx
    else:
        opt.subject = opt.subject or [prompt.split()[-1]]
        token_ids = [token_index(prompt, w) for w in opt.subject]

    if opt.mode == "collect":
        target = opt.target_prompt or insert_word(prompt, opt.subject[0], opt.target_word)
        collect_dir = opt.collect_dir or os.path.join("ingred", prompt.replace(' ', '_'))
        DEBFILTER.update(mode="collect", token_idx=token_ids[0], collect_dir=collect_dir,
                         collect_steps=opt.collect_steps)
        print(f"[collect] source: '{prompt}' | target: '{target}' | m={token_ids[0]} -> {collect_dir}")
    else:
        reverse = opt.reverse * len(opt.debfilter) if len(opt.reverse) == 1 else opt.reverse
        assert len(opt.debfilter) == len(token_ids) == len(reverse), \
            "--debfilter, --subject/--token_idx and --reverse must have the same length"
        filters = [{"deltaG": np.load(p).astype(np.float32).reshape(-1),
                    "token_idx": m,
                    "sign": +1.0 if r else -1.0}
                   for p, m, r in zip(opt.debfilter, token_ids, reverse)]
        DEBFILTER.update(filters=filters, ratio=opt.ratio)
        for p, m, r in zip(opt.debfilter, token_ids, reverse):
            print(f"[apply] {p} -> token {m} ({'reverse' if r else 'forward'}), ratio={opt.ratio}")

    outpath = os.path.join(opt.outdir, prompt.replace(' ', '_'))
    sample_path = os.path.join(outpath, 'samples')
    if opt.mode == "apply":
        os.makedirs(os.path.join(sample_path, 'org'), exist_ok=True)
        os.makedirs(os.path.join(sample_path, 'new'), exist_ok=True)

    precision_scope = autocast if opt.precision == "autocast" else nullcontext
    with torch.no_grad(), precision_scope(opt.device), model.ema_scope():
        org_samples, new_samples = [], []
        for n in trange(opt.n_iter, desc="Sampling"):
            uc = model.get_learned_conditioning(batch_size * [""]) if opt.scale != 1.0 else None
            c = model.get_learned_conditioning(batch_size * [prompt])
            x_T = torch.randn([batch_size] + shape, device=device)

            if opt.mode == "collect":
                c_target = model.get_learned_conditioning(batch_size * [target])

                def stop_after(i):
                    if i + 1 >= opt.collect_steps:
                        raise StopCollection

                try:
                    sampler.sample(S=opt.steps, conditioning=c, batch_size=batch_size, shape=shape,
                                   verbose=False, unconditional_guidance_scale=opt.scale,
                                   unconditional_conditioning=uc, eta=opt.ddim_eta, x_T=x_T,
                                   extra_v=c_target, prmpt=prompt, callback=stop_after)
                except StopCollection:
                    pass
                DEBFILTER["mode"] = "off"
                print(f"[collect] stored value targets in {collect_dir}")
                return

            # DebFilter (new)
            DEBFILTER["mode"] = "apply"
            samples, _ = sampler.sample(S=opt.steps, conditioning=c, batch_size=batch_size, shape=shape,
                                        verbose=False, unconditional_guidance_scale=opt.scale,
                                        unconditional_conditioning=uc, eta=opt.ddim_eta, x_T=x_T)
            x_new = torch.clamp((model.decode_first_stage(samples) + 1.0) / 2.0, 0.0, 1.0)
            new_samples.append(x_new)
            save_images(x_new, os.path.join(sample_path, 'new'), opt.seed, n, wm_encoder)

            # vanilla SD from the same noise (org)
            if not opt.skip_base:
                DEBFILTER["mode"] = "off"
                samples, _ = sampler.sample(S=opt.steps, conditioning=c, batch_size=batch_size, shape=shape,
                                            verbose=False, unconditional_guidance_scale=opt.scale,
                                            unconditional_conditioning=uc, eta=opt.ddim_eta, x_T=x_T)
                x_org = torch.clamp((model.decode_first_stage(samples) + 1.0) / 2.0, 0.0, 1.0)
                org_samples.append(x_org)
                save_images(x_org, os.path.join(sample_path, 'org'), opt.seed, n, wm_encoder)

        DEBFILTER["mode"] = "off"
        if not opt.skip_grid:
            save_grid(new_samples, os.path.join(outpath, f'{opt.seed:06}-new.jpg'), opt.n_rows, wm_encoder)
            if org_samples:
                save_grid(org_samples, os.path.join(outpath, f'{opt.seed:06}-org.jpg'), opt.n_rows, wm_encoder)

    print(f"Samples are in {outpath}")


if __name__ == "__main__":
    main(parse_args())
