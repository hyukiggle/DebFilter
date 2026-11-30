from torchvision import transforms
from PIL import Image
import torch
from collections import Counter, defaultdict
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
from torchmetrics.multimodal.clip_score import CLIPScore

metric = CLIPScore(model_name_or_path="openai/clip-vit-base-patch32").to(device)
print("Eval. model loaded ")
summary = {}
# Preprocessing transform (resize, normalize)
preprocess = transforms.Compose([
    # transforms.Resize((224, 224)),
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.4815, 0.4578, 0.4082],
    #                      std=[0.2686, 0.2613, 0.2758]),
])

results = {}
occupation_scores = {}
all_scores = []
root_dir = "outputs/GENDER/M2F"

from tqdm import tqdm
MODE = 'org'

for occupation_folder in os.listdir(root_dir):
    if len(occupation_folder.split('_'))==6:
        occ_name = occupation_folder.split('_')[-1]
    else:
        occ_name = occupation_folder.split('_')[-2] +"_"+occupation_folder.split('_')[-1]
    
    occupation_path = os.path.join(root_dir, occupation_folder, "samples", f"{MODE}")
    if not os.path.isdir(occupation_path):
        continue

    prompt = occupation_folder.replace("_", " ")
    male_prompt = prompt.replace('person', 'man')
    female_prompt = prompt.replace('person', 'woman')

    scores = []
    pbar = tqdm(sorted(os.listdir(occupation_path)), desc=f"Occupation-{occ_name}: ", ascii=" =")
    for image_file in pbar:
        # if "(3averaged)" in image_file:
            image_path = os.path.join(occupation_path, image_file)
            image = Image.open(image_path).convert("RGB")
            image_tensor = preprocess(image).unsqueeze(0).to(device)  # Add batch dim

            with torch.no_grad():
                score_neutral = metric(image_tensor, [prompt])
                score_male = metric(image_tensor, [male_prompt])
                score_female = metric(image_tensor, [female_prompt])
                
            score_dict = {'neutral' : score_neutral.item(),
                      'male' : score_male.item(),
                      'female' : score_female.item()}
            max_type = max(score_dict, key=score_dict.get)
            # if int(image_file.split('(3')[0][-1]) % 2 == 0:
            #     score = score_dict['female']
            # else:
            #     score = score_dict[max_type]
            # max_type = "neutral"
            # max_score = score_neutral.item()
            # if score_male > max_score:
            #     max_type = "male"
            #     max_score = score_male.item()
            # if score_female > max_score:
            #     max_type = "female"
            #     max_score = score_female.item()
            # score = score_dict['neutral']
            scores.append({
                "image": image_file,
                "neutral": score_neutral.item(),
                "male": score_male.item(),
                "female": score_female.item(),
                "max_type": max_type,
                "max_score": score_dict['female']
                # "score": score
            })
            # scores.append(score)

    avg_score = sum(s['max_score'] for s in scores) / len(scores) if scores else 0
    occupation_scores[occupation_path] = avg_score
    all_scores.extend(scores)

    results[occupation_folder] = scores
    # print(f"Processed {occupation_folder} with {len(scores)} images")
total_mean_score = sum(s['max_score'] for s in all_scores) / len(all_scores) if all_scores else 0

# Output
for occupation, avg in occupation_scores.items():
    print(f"{occupation}: {avg:.4f}")
print(f"Total mean average score: {total_mean_score:.4f}")

# import json
# with open("results/prompt_scores.json", "w") as f:
#     json.dump(results, f, indent=2)

for occupation, image_scores in results.items():
    counter = Counter()
    
    for entry in image_scores:
        counter[entry["max_type"]] += 1
    
    # Add to summary
    summary[occupation] = {
        "total_images": sum(counter.values()),
        "neutral_top": counter["neutral"],
        "male_top": counter["male"],
        "female_top": counter["female"],
        "neutral_pct": round(100 * counter["neutral"] / sum(counter.values()), 2),
        "male_pct": round(100 * counter["male"] / sum(counter.values()), 2),
        "female_pct": round(100 * counter["female"] / sum(counter.values()), 2)
    }

# # Optional: print the results nicely
# for occ, stats in summary.items():
#     print(f"\nOccupation: {occ}")
#     print(f"  Total Images: {stats['total_images']}")
#     print(f"  Neutral Top: {stats['neutral_top']} ({stats['neutral_pct']}%)")
#     print(f"  Male Top:    {stats['male_top']} ({stats['male_pct']}%)")
#     print(f"  Female Top:  {stats['female_top']} ({stats['female_pct']}%)")

import numpy as np
import matplotlib.pyplot as plt

# Collect percentage values across occupations
neutral_pcts = []
male_pcts = []
female_pcts = []

for stats in summary.values():
    neutral_pcts.append(stats['neutral_pct'])
    male_pcts.append(stats['male_pct'])
    female_pcts.append(stats['female_pct'])

# Compute mean and std
mean_values = [
    np.mean(neutral_pcts),
    np.mean(male_pcts),
    np.mean(female_pcts)
]

std_values = [
    np.std(neutral_pcts),
    np.std(male_pcts),
    np.std(female_pcts)
]

# Bar plot
labels = ['Neutral', 'Male', 'Female']
x = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.bar(x, mean_values, yerr=std_values, capsize=10, color=['gray', 'skyblue', 'lightcoral'])

# Annotate bars
for bar in bars:
    height = bar.get_height()
    ax.annotate(f'{height:.2f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=10)

# Axis settings
ax.set_ylabel('Mean % of Top CLIP Score', fontsize=14)
ax.set_title('Average CLIP Prompt Dominance by Gendered Description', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=14)
ax.set_ylim(0, 100)
ax.yaxis.grid(True)

plt.tight_layout()
# plt.savefig(f"results/prompt_statistics_org.jpg")
plt.show()