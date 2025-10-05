import csv
import random
import json

# Load skills from newSkills.csv
skills = []
with open("data/newSkills.csv", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # skip header
    for row in reader:
        skills.append(row[0].strip())

# Sentence templates
templates = [
    "Proficient in {}",
    "Experience with {}",
    "Skilled in {}",
    "Worked on {} projects",
    "Strong understanding of {}",
    "Knowledge of {}",
    "Hands-on with {}",
    "Expert in {}",
    "Familiar with {}",
    "Background in {}"
]

TRAIN_DATA = []

for skill in skills:
    for template in templates:
        sentence = template.format(skill)
        start = sentence.index(skill)
        end = start + len(skill)
        TRAIN_DATA.append((sentence, {"entities": [(start, end, "SKILL")]}))

# Save as JSON for training later
with open("data/generated_train.json", "w", encoding="utf-8") as f:
    json.dump(TRAIN_DATA, f, indent=2, ensure_ascii=False)

print(f"Generated {len(TRAIN_DATA)} training examples!")