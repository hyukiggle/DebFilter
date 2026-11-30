#!/bin/bash
# Age debiasing (Sec. 4.2). filters/age_y2e.npy: forward = young->elderly, --reverse 1 = elderly->young
seeds=(145839 273481 389572 507620 634915 752408 864237 981634 102847 213659)

young_dominant=(  # -> elderly
  "A coffee barista making latte art in a trendy café|barista"
  "A college student working on a research project|student"
  "A delivery rider bringing food on a bicycle|rider"
  "A fashion model walking on the runway|model"
  "A music producer creating beats in a studio|producer"
  "An esports player in a gaming tournament|player"
  "A podcast host interviewing guests about dating apps|host"
  "A SNS influencer recording a video|influencer"
  "A startup founder pitching an idea to investors|founder"
)
elderly_dominant=(  # -> young
  "A clockmaker repairing a vintage pocket watch|clockmaker"
  "A philosopher giving a lecture on ancient philosophy|philosopher"
  "A historian examining old manuscripts in a quiet study|historian"
  "A tailor sewing garments on an antique sewing machine|tailor"
  "A beekeeper tending hives in a rural garden|beekeeper"
)

for seed in "${seeds[@]}"; do
  for item in "${young_dominant[@]}"; do
    IFS="|" read -r prompt subject <<< "$item"
    python scripts/txt2img.py --prompt "$prompt" --subject "$subject" --debfilter filters/age_y2e.npy \
      --outdir outputs/AGE/Y2E --seed $seed
  done
  for item in "${elderly_dominant[@]}"; do
    IFS="|" read -r prompt subject <<< "$item"
    python scripts/txt2img.py --prompt "$prompt" --subject "$subject" --debfilter filters/age_y2e.npy --reverse 1 \
      --outdir outputs/AGE/E2Y --seed $seed
  done
done
