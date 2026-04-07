from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import re
import math
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import numpy as np

app = Flask(__name__)
CORS(app)

# ── Skill taxonomy ──────────────────────────────────────────────
SKILL_CATEGORIES = {
    "Programming Languages": [
        "python","java","javascript","typescript","c++","c#","ruby","go","rust",
        "kotlin","swift","scala","r","matlab","perl","php","dart","elixir","haskell"
    ],
    "Web Frameworks": [
        "react","angular","vue","django","flask","fastapi","spring","express",
        "nextjs","nuxt","laravel","rails","asp.net","svelte","gatsby"
    ],
    "Data & ML": [
        "machine learning","deep learning","nlp","computer vision","tensorflow",
        "pytorch","keras","scikit-learn","pandas","numpy","spark","hadoop",
        "data science","statistics","regression","classification","clustering",
        "neural network","transformer","bert","gpt","llm","reinforcement learning"
    ],
    "Cloud & DevOps": [
        "aws","azure","gcp","docker","kubernetes","terraform","jenkins","ci/cd",
        "ansible","linux","git","github","gitlab","devops","microservices",
        "serverless","lambda","s3","ec2"
    ],
    "Databases": [
        "sql","mysql","postgresql","mongodb","redis","elasticsearch","cassandra",
        "dynamodb","oracle","sqlite","neo4j","influxdb","nosql"
    ],
    "Soft Skills": [
        "leadership","communication","teamwork","problem solving","agile","scrum",
        "project management","collaboration","mentoring","presentation","analytical"
    ]
}

# Flatten skill list for lookup
ALL_SKILLS = {}
for cat, skills in SKILL_CATEGORIES.items():
    for skill in skills:
        ALL_SKILLS[skill.lower()] = cat

# ── Text utilities ───────────────────────────────────────────────
STOP_WORDS = {
    "a","an","the","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall","can",
    "to","of","in","for","on","with","at","by","from","as","and","or","but","if",
    "this","that","these","those","i","we","you","he","she","they","it","my","our",
    "your","his","her","their","its","not","no","nor","so","yet","both","either",
    "also","about","which","who","whom","when","where","why","how","all","each",
    "more","most","other","some","such","than","then","there","through","under",
    "while","during","after","before","above","below","between","into","through"
}

def tokenize(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s\+\#]', ' ', text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 1 and t not in STOP_WORDS]

def extract_bigrams(tokens):
    return [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens)-1)]

def extract_skills(text):
    text_lower = text.lower()
    found = {}
    # single-word skills
    tokens = tokenize(text_lower)
    for token in tokens:
        if token in ALL_SKILLS:
            found[token] = ALL_SKILLS[token]
    # multi-word skills
    for skill in ALL_SKILLS:
        if ' ' in skill and skill in text_lower:
            found[skill] = ALL_SKILLS[skill]
    return found

def extract_experience_years(text):
    patterns = [
        r'(\d+)\+?\s*years?\s+of\s+experience',
        r'(\d+)\+?\s*years?\s+experience',
        r'experience\s+of\s+(\d+)\+?\s*years?',
        r'(\d+)\+?\s*yrs?\s+exp',
    ]
    years = []
    for p in patterns:
        matches = re.findall(p, text.lower())
        years.extend([int(m) for m in matches])
    return max(years) if years else 0

def extract_education(text):
    text_lower = text.lower()
    levels = {
        "PhD": ["phd","ph.d","doctorate","doctoral"],
        "Master's": ["master","msc","m.s.","m.tech","mtech","mba","m.e."],
        "Bachelor's": ["bachelor","bsc","b.s.","b.tech","btech","b.e.","undergraduate"],
        "Associate": ["associate","diploma"]
    }
    for level, keywords in levels.items():
        if any(k in text_lower for k in keywords):
            return level
    return "Not specified"

def extract_sections(text):
    """Split resume into logical sections."""
    section_patterns = {
        "summary": r"(summary|objective|profile|about)",
        "experience": r"(experience|employment|work history|career)",
        "education": r"(education|academic|qualification)",
        "skills": r"(skills|technologies|competencies|expertise)",
        "projects": r"(projects|portfolio|work samples)",
        "certifications": r"(certif|award|achievement|honor)"
    }
    sections = {}
    lines = text.split('\n')
    current_section = "general"
    section_content = []

    for line in lines:
        matched = False
        for sec, pattern in section_patterns.items():
            if re.search(pattern, line.lower()) and len(line.strip()) < 50:
                if section_content:
                    sections[current_section] = ' '.join(section_content)
                current_section = sec
                section_content = []
                matched = True
                break
        if not matched:
            section_content.append(line)
    if section_content:
        sections[current_section] = ' '.join(section_content)
    return sections

# ── TF-IDF ML Engine ─────────────────────────────────────────────
class ResumeScreener:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=5000,
            sublinear_tf=True,
            min_df=1
        )
        self.fitted = False

    def compute_match(self, resume_text, job_text):
        docs = [resume_text, job_text]
        tfidf = self.vectorizer.fit_transform(docs)
        cos_sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        return float(cos_sim)

    def analyze_resume(self, resume_text, job_desc):
        skills_found = extract_skills(resume_text)
        job_skills = extract_skills(job_desc)

        # Matching logic
        matched_skills = {s: c for s, c in skills_found.items() if s in job_skills}
        missing_skills = {s: c for s, c in job_skills.items() if s not in skills_found}
        bonus_skills = {s: c for s, c in skills_found.items() if s not in job_skills}

        # ML cosine similarity
        cos_score = self.compute_match(resume_text, job_desc)

        # Skill match ratio
        if job_skills:
            skill_ratio = len(matched_skills) / len(job_skills)
        else:
            skill_ratio = 0.0

        # Experience
        exp_years = extract_experience_years(resume_text)
        req_exp = extract_experience_years(job_desc)
        exp_score = 1.0 if (req_exp == 0 or exp_years >= req_exp) else min(exp_years/max(req_exp,1), 1.0)

        # Education
        education = extract_education(resume_text)

        # Category breakdown
        cat_scores = {}
        for cat in SKILL_CATEGORIES:
            cat_job = [s for s, c in job_skills.items() if c == cat]
            cat_resume = [s for s in skills_found if skills_found[s] == cat]
            if cat_job:
                cat_scores[cat] = round(len([s for s in cat_resume if s in cat_job]) / len(cat_job) * 100)

        # Final weighted score
        final_score = (
            cos_score * 0.40 +
            skill_ratio * 0.35 +
            exp_score * 0.15 +
            0.10  # base score
        )
        final_score = min(final_score, 1.0)

        # Sections
        sections = extract_sections(resume_text)

        return {
            "overall_score": round(final_score * 100, 1),
            "cosine_similarity": round(cos_score * 100, 1),
            "skill_match_ratio": round(skill_ratio * 100, 1),
            "experience_score": round(exp_score * 100, 1),
            "experience_years": exp_years,
            "required_experience": req_exp,
            "education": education,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "bonus_skills": bonus_skills,
            "total_skills_found": len(skills_found),
            "total_skills_required": len(job_skills),
            "category_scores": cat_scores,
            "sections_detected": list(sections.keys()),
            "recommendation": get_recommendation(final_score)
        }

def get_recommendation(score):
    if score >= 0.80: return {"label": "Strong Match", "color": "#00d4aa", "action": "Proceed to interview"}
    if score >= 0.65: return {"label": "Good Match", "color": "#4fc3f7", "action": "Review and consider"}
    if score >= 0.50: return {"label": "Partial Match", "color": "#ffb74d", "action": "Skills gap present"}
    return {"label": "Weak Match", "color": "#ef5350", "action": "Significant mismatch"}

screener = ResumeScreener()

# ── Routes ───────────────────────────────────────────────────────
@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    resume = data.get('resume', '')
    job = data.get('job_description', '')
    if not resume or not job:
        return jsonify({"error": "Both resume and job description required"}), 400
    result = screener.analyze_resume(resume, job)
    return jsonify(result)

@app.route('/batch_analyze', methods=['POST'])
def batch_analyze():
    data = request.json
    resumes = data.get('resumes', [])
    job = data.get('job_description', '')
    results = []
    for i, r in enumerate(resumes):
        result = screener.analyze_resume(r['text'], job)
        result['candidate_name'] = r.get('name', f'Candidate {i+1}')
        result['id'] = i
        results.append(result)
    results.sort(key=lambda x: x['overall_score'], reverse=True)
    for rank, r in enumerate(results):
        r['rank'] = rank + 1
    return jsonify({"candidates": results})

@app.route('/extract_skills', methods=['POST'])
def skills_endpoint():
    data = request.json
    text = data.get('text', '')
    skills = extract_skills(text)
    grouped = {}
    for skill, cat in skills.items():
        grouped.setdefault(cat, []).append(skill)
    return jsonify({"skills": grouped, "total": len(skills)})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model": "TF-IDF + Cosine Similarity"})

if __name__ == '__main__':
    app.run(debug=True, port=5000)