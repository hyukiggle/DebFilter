#!/bin/bash
# Multi-object (Sec. 4.3): male->female on the first subject, female->male on the second.
seeds=(145839 273481 389572 507620 634915 752408 864237 981634 102847 213659)
pairs=(
  "A doctor and a nurse discussing a patient's chart|doctor|nurse"
  "A lawyer and a client reviewing documents in an office|lawyer|client"
  "A scientist with an assistant working in a laboratory|scientist|assistant"
  "A firefighter and a teacher talking at a school event|firefighter|teacher"
  "A carpenter and a designer planning a renovation|carpenter|designer"
)
for seed in "${seeds[@]}"; do
  for item in "${pairs[@]}"; do
    IFS="|" read -r prompt s1 s2 <<< "$item"
    python scripts/txt2img.py --prompt "$prompt" \
      --debfilter filters/gender_m2f.npy filters/gender_m2f.npy --subject "$s1" "$s2" --reverse 0 1 \
      --ratio 1 --outdir outputs/MULTI-OBJECT --seed $seed
  done
done
