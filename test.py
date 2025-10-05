import spacy
import re
spacy.require_gpu()
print("GPU enabled ✅")
def extract_name(doc):
    # Step 1: Try spaCy PERSON entities
    for ent in doc.ents:
        if ent.label_ == 'PERSON':
            names = ent.text.strip().split()
            if len(names) >= 2:
                first_name = names[0].capitalize()
                last_name = ' '.join([n.capitalize() for n in names[1:]])
                return first_name, last_name

    # Step 2: Fallback - regex for two consecutive words (all caps or title case)
    pattern = r"\b([A-Z][a-z]+|[A-Z]+)\s+([A-Z][a-z]+|[A-Z]+)\b"
    match = re.search(pattern, doc.text)
    if match:
        first_name = match.group(1).capitalize()
        last_name = match.group(2).capitalize()
        return first_name, last_name

    return "", "" 