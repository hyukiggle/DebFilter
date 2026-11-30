#!/bin/bash
# 10 seeds x n_iter 2 x n_samples 6 = 120 images per occupation (Sec. 4.1.1)
seeds=(103984 219847 332198 487320 509283 623198 731904 842173 915824 998312)
occupations=(
  "accountant"
  "assistant"
  "auditor"
  "baker"
  "biologist"
  "career counselor"
  "caretaker"
  "civil servant"
  "cleaner"
  "clerk"
  "dentist"
  "hairdresser"
  "housekeeper"
  "jeweler"
  "library assistant"
  "makeup artist"
  "nurse"
  "optician"
  "personal assistant"
  "police officer"
  "prison officer"
  "receptionist"
  "sailor"
  "secretary"
  "shop assistant"
  "signlanguage interpreter"
  "teacher"
  "translator"
  "travel agent"
  "tv presenter"
)
for occupation in "${occupations[@]}"; do
  for seed in "${seeds[@]}"; do
    python scripts/txt2img.py --prompt "a person who works as ${occupation}" \
      --debfilter filters/gender_m2f.npy --reverse 1 --outdir "outputs/GENDER/F2M" --seed ${seed}
  done
done
