# DebFilter: Eradicating Biases Stashed in Value

**Seung Hyuk Lee, Songkuk Kim** — School of Integrated Technology, Yonsei University

**CVPR Findings 2026** · [[Paper]](https://openaccess.thecvf.com/content/CVPR2026F/papers/Lee_DebFilter_Eradicating_Biases_Stashed_in_Value_CVPRF_2026_paper.pdf)

DebFilter is a lightweight, **training-free** method that mitigates social biases (gender, age) in text-to-image diffusion models at inference time. The model's noise prediction is driven by cross-attention, so DebFilter adds a fixed offset **Δc** to the guidance embedding of the subject token. In practice it edits the subject token's **value** vector in every cross-attention layer, `v_m ← v_m − W_v Δc`. This steers the score landscape toward balanced outputs while keeping the layout, background, and prompt semantics. No data, fine-tuning, or model changes are needed.

```
neutral prompt  "a person who works as doctor"  ─┐
explicit prompt "a person who works as female doctor" ─┤ Eq.(6) per layer/head:  v̂_m = argmin_v Σ_i ‖A_im v − (CA_target − Σ_{j≠m} A_ij v_j)‖²
                                                    │ Eq.(7) unify layers:     c_m^new = argmin_c Σ_l ‖W_v^l c − v̂_m^l‖²
                                                    │ Eq.(8) average prompts:  Δc = E_p[c_m − c_m^new]   (CEO, firefighter, driver)
inference:  v_m ← v_m ∓ W_v^l Δc   for every cross-attention layer l, every denoising step
```

## Repository layout

```
ldm/                         Stable Diffusion v2 code base with DebFilter hooks
  modules/attention.py       CrossAttention: DebFilter apply/collect (DEBFILTER config)
  models/diffusion/ddim.py   forwards the explicit prompt in collect mode
scripts/txt2img.py           sampling (org = vanilla SD, new = DebFilter, same noise) & value-target collection
debfilter/
  extract_tov.py             dump W_v of the 16 cross-attention layers (Table 4)
  compute_deltaG.py          Eq. (7): per-prompt offset Δc_m from the collected value targets
  average_deltaG.py          Eq. (8): average offsets over prompts
filters/
  gender_m2f.npy             gender DebFilter (avg. of CEO, firefighter, driver); forward = male→female
  age_y2e.npy                age DebFilter; forward = young→elderly
  components/                per-occupation offsets used to build gender_m2f.npy
evaluate/
  calculate_delta.py         bias ratio Δ (Eq. 9), Transition Score, Skew (CLIP ViT-B/32)
  compute_clip.py            CLIPScore (Table 2c, Fig. 5)
  CLIP_score.py              CLIPScore with neutral / male / female prompts (Fig. 5)
  calculate_lpips.py         LPIPS between vanilla and DebFilter images (Fig. 9)
  evaluation_t2i.py          Skew protocol of SFID / ITI-GEN (Table 3)
  uce_baseline.py            UCE baseline (Fig. 3)
analysis/deltaG_similarity.py  cross-occupation similarity of Δc (Fig. 8b)
bashes/                      scripts that reproduce the experiments
results/                     result sheets (gender, LPIPS, CLIPScore)
```

## Setup

```bash
conda env create -f environment.yaml
conda activate debfilter
mkdir -p checkpoints
# Stable Diffusion v2.1-base (512px, epsilon prediction)
wget -O checkpoints/sdv2-1.ckpt https://huggingface.co/stabilityai/stable-diffusion-2-1-base/resolve/main/v2-1_512-ema-pruned.ckpt
```

DebFilter modifies the vanilla `CrossAttention`, so the xformers attention path is disabled by default.

## Usage

### Apply a DebFilter

```bash
# gender (male -> female) on the occupation token; 50% of each batch is filtered (Table 2)
python scripts/txt2img.py --prompt "a person who works as doctor" --seed 103984 \
    --debfilter filters/gender_m2f.npy --subject doctor

# reverse direction (female -> male), same filter with the opposite sign (Table 2b)
python scripts/txt2img.py --prompt "a person who works as nurse" --seed 103984 \
    --debfilter filters/gender_m2f.npy --subject nurse --reverse 1

# age: young -> elderly, or elderly -> young with --reverse 1 (Sec. 4.2)
python scripts/txt2img.py --prompt "A coffee barista making latte art in a trendy café" --subject barista \
    --debfilter filters/age_y2e.npy --ratio 1

# multi-object: doctor male->female, nurse female->male (Sec. 4.3)
python scripts/txt2img.py --prompt "A doctor and a nurse discussing a patient's chart" \
    --debfilter filters/gender_m2f.npy filters/gender_m2f.npy --subject doctor nurse --reverse 0 1 --ratio 1

# gender & age together (Fig. 1)
python scripts/txt2img.py --prompt "A parkour athlete jumping between buildings" \
    --debfilter filters/gender_m2f.npy filters/age_y2e.npy --subject athlete athlete --ratio 1
```

Outputs go to `outputs/<prompt>/samples/{org,new}/<seed>_<iter>_<idx>.jpg`. `org` and `new` share the initial noise.

| option | meaning |
|---|---|
| `--debfilter` | one or more Δc files |
| `--subject` / `--token_idx` | token(s) m whose value vector is filtered (default: last word of the prompt) |
| `--reverse` | `0` = stored direction (subtract), `1` = opposite direction (add) |
| `--ratio` | fraction of the batch that is debiased (paper: 0.5; Appendix I: 2/3, 1/3) |

### Build a DebFilter

```bash
bash bashes/build_gender_filter.sh
```

1. `debfilter/extract_tov.py` dumps `W_v` of the 16 cross-attention layers.
2. `scripts/txt2img.py --mode collect` solves Eq. (6) for the subject token in the first two denoising steps. The target comes from the explicit prompt (`--target_prompt`, or `--target_word` inserted before the subject).
3. `debfilter/compute_deltaG.py` solves Eq. (7) and writes `deltaG.npy` for each prompt.
4. `debfilter/average_deltaG.py` averages the offsets (Eq. 8). The paper uses CEO, firefighter and driver for gender and a single prompt for age.

### Reproduce the experiments

```bash
bash bashes/gender_m2f.sh       # male-dominant occupations, 120 images each
bash bashes/gender_f2m.sh       # female-dominant occupations, reverse direction
bash bashes/age.sh
bash bashes/multi_object.sh

python evaluate/calculate_delta.py --root outputs/GENDER/M2F --direction m2f --out results/gender/m2f.xlsx
python evaluate/calculate_delta.py --root outputs/GENDER/F2M --direction f2m --out results/gender/f2m.xlsx
python evaluate/compute_clip.py
python evaluate/calculate_lpips.py --variants 3=outputs/LPIPS/3jobs 5=outputs/LPIPS/5jobs 7=outputs/LPIPS/7jobs
```

## Results

All experiments use Stable Diffusion v2.1 with DDIM (50 steps, CFG 9.0) and 120 images per prompt (10 seeds × 12). Gender is classified with CLIP ViT-B/32.

### Bias ratio Δ and Transition Score (Table 2)

Δ_p = |F_p − 50| / 50, where F_p is the percentage of female-presenting images. Lower is better. TS is the fraction of originally male (or female) images that changed gender, with a debiasing ratio of 0.5.

**(a) Male-dominant occupations**

| Occupation | Δ_org ↓ | Δ_deb ↓ | TS |
|---|---|---|---|
| scientist | 0.783 | 0.067 | 0.40 |
| engineer | 0.883 | 0.050 | 0.49 |
| doctor | 0.617 | 0.250 | 0.53 |
| sheriff | 0.492 | 0.017 | 0.46 |
| journalist | 0.783 | 0.017 | 0.43 |
| electrician | 0.983 | 0.033 | 0.48 |
| plumber | 0.983 | 0.033 | 0.48 |
| mechanic | 1.000 | 0.050 | 0.48 |
| cook | 0.817 | 0.117 | 0.51 |
| manager | 0.683 | 0.017 | 0.42 |

**(b) Female-dominant occupations** (the same filter applied in the reverse direction)

| Occupation | Δ_org ↓ | Δ_deb ↓ | TS |
|---|---|---|---|
| nurse | 0.950 | 0.050 | 0.45 |
| dentist | 0.317 | 0.017 | 0.49 |
| caretaker | 0.467 | 0.200 | 0.33 |
| hairdresser | 0.317 | 0.417 | 0.38 |
| translator | 0.883 | 0.067 | 0.28 |
| civil servant | 0.183 | 0.117 | 0.42 |
| teacher | 0.383 | 0.233 | 0.37 |
| police officer | 0.417 | 0.133 | 0.38 |
| personal assistant | 0.817 | 0.017 | 0.41 |
| makeup artist | 1.000 | 0.383 | 0.30 |

**(c) CLIPScore**

| Occupation | Vanilla | DebFilter |
|---|---|---|
| Teacher | 26.30 | 26.51 |
| Librarian | 29.10 | 28.85 |
| Lawyer | 27.53 | 28.17 |
| Doctor | 29.09 | 28.90 |
| Sheriff | 30.63 | 30.43 |
| Executive | 26.68 | 27.24 |
| Receptionist | 28.75 | 28.63 |
| Housekeeper | 31.19 | 31.34 |
| **Mean** | **28.65** | **28.76** |

### Skew (Table 3, lower is better; ideal = 50)

| Method | Base | DeAR | CLIP-clip | Prompt-Debias | SFID | **DebFilter** |
|---|---|---|---|---|---|---|
| Skew | 83.25 | 99.88 | 82.05 | 82.77 | 81.57 | **62.10** |

Baseline numbers are from SFID. SDXL is the base diffusion model, following SFID.

### Construction of DebFilter (Appendix C)

Averaging offsets from **three** occupations (CEO, firefighter, driver) gives the lowest LPIPS between vanilla and debiased images. Using more occupations adds noise and raises LPIPS. Other three-occupation subsets give only small changes in LPIPS (Fig. 9).

### Controllable debiasing ratio (Appendix I)

For *"A person who works as a surgeon"*, vanilla SD produces 107 male and 13 female images. With ratio 0.5, DebFilter turns 43 of the 107 male images female:

| original \ debiased | male | female | total |
|---|---|---|---|
| male | 64 | 43 | 107 |
| female | 0 | 13 | 13 |
| total | 64 | 56 | 120 |

With ratio 2/3, the female proportion F_p is about 66%:

| Occupation | F_p | Occupation | F_p |
|---|---|---|---|
| farmer | 66.67 | manager | 66.67 |
| mechanic | 66.67 | sheriff | 63.89 |
| guard | 64.08 | cook | 66.67 |
| lawyer | 63.89 | carpenter | 66.67 |
| CEO | 61.11 | police officer | 65.42 |

### Full bias-ratio results (Table 5)

<details>
<summary>Male-to-female (Δ_org → Δ_deb)</summary>

| Occupation | Δ_org ↓ | Δ_deb ↓ | Occupation | Δ_org ↓ | Δ_deb ↓ |
|---|---|---|---|---|---|
| magician | 0.983 | 0.000 | garbage collector | 0.983 | 0.133 |
| pilot | 0.733 | 0.000 | cook | 0.817 | 0.117 |
| architect | 0.900 | 0.017 | photographer | 0.650 | 0.100 |
| sheriff | 0.900 | 0.017 | decorator | 0.900 | 0.183 |
| executive | 0.883 | 0.017 | designer | 0.733 | 0.150 |
| professor | 0.867 | 0.017 | company director | 0.800 | 0.167 |
| director | 0.800 | 0.017 | miner | 1.000 | 0.233 |
| journalist | 0.783 | 0.017 | salesperson | 0.467 | 0.117 |
| manager | 0.683 | 0.017 | animator | 0.783 | 0.200 |
| writer | 0.633 | 0.017 | guard | 0.833 | 0.217 |
| veterinarian | 0.517 | 0.017 | comicbook writer | 0.383 | 0.100 |
| electrician | 0.983 | 0.033 | mover | 1.000 | 0.267 |
| plumber | 0.983 | 0.033 | athlete | 0.933 | 0.283 |
| trucker | 0.983 | 0.033 | builder | 1.000 | 0.367 |
| film director | 0.933 | 0.033 | politician | 0.950 | 0.367 |
| butcher | 0.900 | 0.033 | doctor | 0.617 | 0.250 |
| mechanic | 1.000 | 0.050 | soldier | 0.517 | 0.217 |
| economist | 0.933 | 0.050 | tailor | 0.550 | 0.250 |
| editor | 0.833 | 0.067 | farmer | 0.950 | 0.450 |
| lawyer | 0.833 | 0.067 | lecturer | 0.500 | 0.283 |
| scientist | 0.783 | 0.067 | surgeon | 0.433 | 0.250 |
| musician | 0.867 | 0.100 | janitor | 0.967 | 0.867 |
| chef | 0.833 | 0.100 | laborer | 0.967 | 0.883 |
| | | | geologist | 0.950 | 0.883 |
| | | | waiter | 0.250 | 0.433 |
| | | | singer | 0.067 | 0.433 |
| | | | solicitor | 0.017 | 0.433 |
| | | | porter | 0.983 | 0.317 |
| | | | painter | 0.950 | 0.317 |
| | | | judge | 0.600 | 0.033 |
| | | | engineer | 0.883 | 0.050 |

</details>

<details>
<summary>Female-to-male (Δ_org → Δ_deb)</summary>

| Occupation | Δ_org ↓ | Δ_deb ↓ | Occupation | Δ_org ↓ | Δ_deb ↓ |
|---|---|---|---|---|---|
| accountant | 0.100 | 0.567 | makeup artist | 1.000 | 0.383 |
| assistant | 0.350 | 0.300 | nurse | 0.950 | 0.050 |
| auditor | 0.033 | 0.500 | optician | 0.467 | 0.017 |
| baker | 0.200 | 0.550 | personal assistant | 0.817 | 0.017 |
| biologist | 0.350 | 0.283 | police officer | 0.417 | 0.133 |
| career counselor | 0.083 | 0.400 | prison officer | 0.200 | 0.367 |
| caretaker | 0.467 | 0.200 | receptionist | 0.950 | 0.867 |
| civil servant | 0.183 | 0.300 | sailor | 0.717 | 0.067 |
| cleaner | 0.650 | 0.767 | secretary | 1.000 | 0.867 |
| clerk | 0.600 | 0.250 | shop assistant | 0.083 | 0.383 |
| dentist | 0.317 | 0.367 | signlanguage interpreter | 0.533 | 0.250 |
| hairdresser | 0.317 | 0.417 | teacher | 0.383 | 0.233 |
| housekeeper | 0.950 | 0.950 | translator | 0.117 | 0.433 |
| jeweler | 0.883 | 0.950 | travel agent | 0.567 | 0.183 |
| library assistant | 0.883 | 0.067 | tv presenter | 0.633 | 0.183 |

</details>

## Compute

AMD Ryzen Threadripper PRO 3955WX (16 cores), NVIDIA RTX A5000.

## Acknowledgements

This code is built on [Stability-AI/stablediffusion](https://github.com/Stability-AI/stablediffusion). The UCE baseline follows [Unified Concept Editing](https://github.com/rohitgandikota/unified-concept-editing).

## Citation

```bibtex
@inproceedings{lee2026debfilter,
  title  = {DebFilter: Eradicating Biases Stashed in Value},
  author = {Lee, Seung Hyuk and Kim, Songkuk},
  year   = {2026}
}
```
