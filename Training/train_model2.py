import os
import spacy
import random
import json
from spacy.training.example import Example

# Load generated training data from JSON
with open("../data/generated_train.json", encoding="utf-8") as f:
    TRAIN_DATA_JSON = json.load(f)

# Convert JSON to the format [(text, {"entities": [...]})]
TRAIN_DATA = [(item[0], item[1]) for item in TRAIN_DATA_JSON]

print(f"Loaded {len(TRAIN_DATA)} training examples.")

# Function to train the NER model
def train_spacy_ner(data, iterations=20):
    nlp = spacy.blank("en")  # Create a blank English model

    # Add NER pipeline
    if "ner" not in nlp.pipe_names:
        ner = nlp.add_pipe("ner", name="ner", last=True)
    else:
        ner = nlp.get_pipe("ner")

    ner.add_label("SKILL")  # Add label

    # Begin training
    optimizer = nlp.begin_training()

    for itn in range(iterations):
        random.shuffle(data)
        losses = {}
        for text, annotations in data:
            doc = nlp.make_doc(text)
            example = Example.from_dict(doc, annotations)
            nlp.update([example], drop=0.5, sgd=optimizer, losses=losses)
        print(f"Iteration {itn+1}/{iterations} - Losses: {losses}")

    return nlp

# Train the NER model
trained_nlp_skills = train_spacy_ner(TRAIN_DATA, iterations=30)

# Test the trained model
test_text = "Proficiency in Python and JavaScript is required."
doc_test = trained_nlp_skills(test_text)
print("Detected skills:")
for ent in doc_test.ents:
    if ent.label_ == "SKILL":
        print(f"- {ent.text}")

# Save the model
output_dir = "../TrainedModel/Train_1"  # Update path if needed

trained_nlp_skills.to_disk(output_dir)
print(f"Model saved to: {output_dir}")
