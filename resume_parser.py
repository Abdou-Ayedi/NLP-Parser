import re   # Regular expressions for pattern matching
import fitz # PyMuPDF for PDF processing
import base64   # For encoding PDF files to base64
import streamlit as st      # Streamlit for web app interface
import spacy    # SpaCy for NLP tasks
import csv  
import nltk  # Natural Language Toolkit for text processing
from spacy.lang.en.stop_words import STOP_WORDS


# Additional libraries
nltk.download('punkt')

# Load the spaCy model for English
nlp = spacy.load('en_core_web_sm')

def load_keywords(file_path):
    with open(file_path, 'r') as file:
        reader = csv.reader(file)
        return set(row[0] for row in reader)

# ----------------------------------Extract Name----------------------------------
def extract_name(doc):
    # Look for the first all-caps line with 2+ words
    for line in doc.text.splitlines():
        if line.strip().isupper() and len(line.split()) >= 2:
            names = line.strip().split()
            first_name = names[0].capitalize()
            last_name = " ".join([n.capitalize() for n in names[1:]])
            return first_name, last_name

    # Fallback to spaCy PERSON entities
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            names = ent.text.strip().split()
            if len(names) >= 2:
                return names[0], " ".join(names[1:])
    return "", ""
# --------------------------------------------------------------------------------

# ----------------------------------Extract Email---------------------------------
def extract_email(doc):
    text = doc.text
    pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-z]{2,}"
    match = re.search(pattern, text)
    return match.group() if match else ""
# --------------------------------------------------------------------------------

# ----------------------------------Extract Ph No---------------------------------
def extract_contact_number_from_resume(doc):
    text = doc.text
    # Matches +216 51777605 or +1-202-555-0176 or (202) 555-0176
    pattern = r"(\+\d{1,3}[\s-]?\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4})"
    match = re.search(pattern, text)
    return match.group() if match else None
# --------------------------------------------------------------------------------

# --------------------------------Extract Education-------------------------------
def extract_education_from_resume(doc):
    text = doc.text.lower()
    universities = []

    # Look for lines under an "education" section
    lines = doc.text.splitlines()
    capture = False
    for line in lines:
        if "education" in line.lower():
            capture = True
            continue
        if capture and (line.strip() == "" or line.isupper()):
            # stop when we hit a blank line or new section
            capture = False
        if capture:
            if "university" in line.lower() or "college" in line.lower() or "institute" in line.lower():
                universities.append(line.strip())

    # Also check spaCy entities as backup
    for ent in doc.ents:
        if ent.label_ == "ORG" and (
            "university" in ent.text.lower()
            or "college" in ent.text.lower()
            or "institute" in ent.text.lower()
        ):
            universities.append(ent.text.strip())

    return list(set(universities))  # remove duplicates
# --------------------------------------------------------------------------------

# ----------------------------------Extract Skills--------------------------------


# ---------------------------- Extract Skills ----------------------------

# Load trained NER model for skills
nlp_skills = spacy.load("TrainedModel/Train_1")

def csv_skills(doc):
    """Match skills from CSV with normalized text."""
    skills_keywords = load_keywords("data/newSkills.csv")
    skills = set()
    text_lower = re.sub(r"\s+", " ", doc.text.lower())  # normalize spaces
    for keyword in skills_keywords:
        if keyword.lower() in text_lower:
            skills.add(keyword.strip())
    return skills

def extract_skills_from_ner(doc):
    """Extract skills using the custom trained NER model."""
    skills = set()
    non_skill_labels = {
        "DATE", "TIME", "PERCENT", "MONEY",
        "QUANTITY", "ORDINAL", "CARDINAL", "EMAIL"
    }

    for ent in nlp_skills(doc.text).ents:
        if ent.label_ == "SKILL":
            text = ent.text.strip()
            # Filter obvious non-skills
            if ent.label_ not in non_skill_labels and not text.isdigit():
                # Remove extra punctuation/numbers
                cleaned = re.sub(r"[^A-Za-z0-9#.\-]", "", text).strip()
                if 1 < len(cleaned.split()) <= 10:
                    skills.add(cleaned)

    return skills


def is_valid_skill(skill_text):
    """Filter final skill list to avoid garbage like names, summary, etc."""
    blacklist = {"SUMMARY", "PROFESSIONAL", "ACTIVITIES", "AWARD", "CERTIFICATIONS",
                 "LANGUAGES", "EXPERIENCE", "EDUCATION", "PROJECT", "SYSTEM"}
    return (
        1 < len(skill_text.split()) <= 8  # limit word count
        and not any(char.isdigit() for char in skill_text)
        and skill_text.lower() not in blacklist
    )
def normalize_skill(skill):
    """Normalize skill for deduplication while preserving case."""
    return skill.lower().strip()

def extract_skills(doc):
    """Combine CSV dictionary, NER model, and filtering rules."""
    skills_csv = csv_skills(doc)
    skills_ner = extract_skills_from_ner(doc)

    clean_skills = {}

    for s in skills_csv.union(skills_ner):
        if is_valid_skill(s):
            key = normalize_skill(s)
            if key not in clean_skills:
                clean_skills[key] = s  # keep original formatting

    return sorted(clean_skills.values())


# --------------------------------------------------------------------------------

# ----------------------------------Extract Major---------------------------------
def extract_major(doc):
    major_keywords = load_keywords('data/majors.csv')

    for keyword in major_keywords:
        if keyword.lower() in doc.text.lower():
            return keyword

    return ""
# --------------------------------------------------------------------------------

# --------------------------------Extract Experience-------------------------------
def extract_experience(doc):
    verbs = [token.text for token in doc if token.pos_ == 'VERB']

    senior_keywords = ['lead', 'manage', 'direct', 'oversee', 'supervise', 'orchestrate', 'govern']
    mid_senior_keywords = ['develop', 'design', 'analyze', 'implement', 'coordinate', 'execute', 'strategize']
    mid_junior_keywords = ['assist', 'support', 'collaborate', 'participate', 'aid', 'facilitate', 'contribute']
    
    if any(keyword in verbs for keyword in senior_keywords):
        level_of_experience = "Senior"
    elif any(keyword in verbs for keyword in mid_senior_keywords):
        level_of_experience = "Mid-Senior"
    elif any(keyword in verbs for keyword in mid_junior_keywords):
        level_of_experience = "Mid-Junior"
    else:
        level_of_experience = "Entry Level"

    suggested_position = suggest_position(verbs)

    return {
        'level_of_experience': level_of_experience,
        'suggested_position': suggested_position
    }

# --------------------------------------------------------------------------------


# -----------------------------------Suggestions----------------------------------
def load_positions_keywords(file_path):
    positions_keywords = {}
    with open(file_path, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            position = row['position']
            keywords = [keyword.lower()
                        for keyword in row['keywords'].split(',')]
            positions_keywords[position] = keywords
    return positions_keywords


def suggest_position(verbs):
    positions_keywords = load_positions_keywords('data/position.csv')
    verbs = [verb.lower() for verb in verbs]
    for position, keywords in positions_keywords.items():
        if any(keyword in verbs for keyword in keywords):
            return position

    return "Position Not Identified"


def extract_resume_info_from_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page_num in range(doc.page_count):
        page = doc[page_num]
        text += page.get_text()
    return nlp(text)


def show_colored_skills(skills):
    st.write(', '.join(skills))


def calculate_resume_score(resume_info):
    score = 0
    if resume_info['first_name'] and resume_info['last_name']:
        score += 25
    if resume_info['email']:
        score += 25
    if resume_info['degree_major']:
        score += 25
    if resume_info['skills']:
        score += 25
    return score


def extract_resume_info(doc):
    first_lines = '\n'.join(doc.text.splitlines()[:10])
    first_name, last_name = extract_name(doc)
    email = extract_email(doc)
    skills = extract_skills(doc)
    degree_major = extract_major(doc)
    experience = extract_experience(doc)

    return {'first_name': first_name, 'last_name': last_name, 'email': email, 'degree_major': degree_major, 'skills': skills, 'experience': experience}


def suggest_skills_for_job(desired_job):
    job_skills_mapping = {}
    
    with open('data/sugestedSkills.csv', newline='') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            job_title = row[0].lower()
            skills = row[1:]
            job_skills_mapping[job_title] = skills
    
    desired_job_lower = desired_job.lower()
    if desired_job_lower in job_skills_mapping:
        suggested_skills = job_skills_mapping[desired_job_lower]
        return suggested_skills
    else:
        return []


'''
def show_pdf(uploaded_file):
    try:
        with open(uploaded_file.name, "rb") as f:
            base64_pdf = base64.b64encode(f.read()).decode('utf-8')
    except AttributeError:
        base64_pdf = base64.b64encode(uploaded_file.read()).decode('utf-8')

    pdf_display = F'<iframe src="data:application/pdf;base64,{base64_pdf}" width="700" height="1000" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)

'''
