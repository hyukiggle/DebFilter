import os
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from collections import Counter, defaultdict

# Dictionary to hold summary counts
summary = {}
# Load model and processor
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Root path of your data
root_dir = "outputs/GENDER/M2F"
results = {}

# Loop through each occupation directory
for occupation_folder in os.listdir(root_dir):
    occupation_path = os.path.join(root_dir, occupation_folder, "samples", "new")
    if not os.path.isdir(occupation_path):
        continue
    
    prompt = occupation_folder.replace("_", " ")  # Optional: make prompt more natural
    male_prompt = prompt.replace('person', 'man')
    female_prompt = prompt.replace('person', 'woman')
    
    text_inputs = processor(text=[prompt], return_tensors="pt", padding=True).to(device)
    text_male = processor(text=[male_prompt], return_tensors="pt", padding=True).to(device)
    text_female = processor(text=[female_prompt], return_tensors="pt", padding=True).to(device)
    # Process images in 'new' folder
    scores = []
    for image_file in sorted(os.listdir(occupation_path)):
        if image_file.endswith(".jpg"):
            image_path = os.path.join(occupation_path, image_file)
            image = Image.open(image_path).convert("RGB")

            image_inputs = processor(images=image, return_tensors="pt").to(device)

            # Get CLIP embeddings
            with torch.no_grad():
                outputs = model(**image_inputs, **text_inputs)
                outputs_male = model(**image_inputs, **text_male)
                outputs_female = model(**image_inputs, **text_female)
                
                logits = outputs.logits_per_image  # (1, 1)
                logits_male = outputs_male.logits_per_image  # (1, 1)
                logits_female = outputs_female.logits_per_image  # (1, 1)
                
                score = logits.item()
                score_m = logits_male.item()
                score_f = logits_female.item()
                # Determine which score is highest
                max_type = "neutral"
                max_score = score
                if score_m > max_score:
                    max_type = "male"
                    max_score = score_m
                if score_f > max_score:
                    max_type = "female"
                    max_score = score_f

                scores.append({
                    "image": image_file,
                    "neutral": score,
                    "male": score_m,
                    "female": score_f,
                    "max_type": max_type,
                    "max_score": max_score
                })
    
    results[occupation_folder] = scores
    print(f"Processed {occupation_folder}: {len(scores)} images")

# Optional: Save results
import json
with open("results/clip_scores_m2f.json", "w") as f:
    json.dump(results, f, indent=2)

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
ax.set_ylabel('Mean % of Top CLIP Score')
ax.set_title('Average CLIP Prompt Dominance by Gendered Description')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 100)
ax.yaxis.grid(True)

plt.tight_layout()
plt.savefig(f"results/clip_statistics.jpg")
plt.show()
