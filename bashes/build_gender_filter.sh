#!/bin/bash
# Build the gender DebFilter from CEO, firefighter and driver (Sec. 4, Appendix C).
python debfilter/extract_tov.py --out delta/toV
for occ in CEO firefighter driver; do
  python scripts/txt2img.py --mode collect --prompt "a person who works as ${occ}" \
    --target_prompt "a person who works as female ${occ}" --subject ${occ} \
    --n_samples 1 --n_iter 1 --collect_dir ingred/a_person_who_works_as_${occ}
done
python debfilter/compute_deltaG.py --tov delta/toV --ingred ingred/a_person_who_works_as_{CEO,firefighter,driver}
python debfilter/average_deltaG.py --out filters/gender_m2f.npy \
  --inputs ingred/a_person_who_works_as_{CEO,firefighter,driver}/deltaG.npy
