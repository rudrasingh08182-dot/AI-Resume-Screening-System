# AI Resume Screener

A lightweight resume screening tool that uses TF-IDF and cosine similarity to score resumes against job descriptions. This project includes both a Flask backend API and a polished static frontend UI for single-candidate, batch, and skill extraction workflows.

## Project Structure

- `Backend app.py` - Flask API implementing resume analysis, batch screening, and skill extraction.
- `Resume_screener.HTML` - Static frontend interface with a dark-themed dashboard and in-browser ML logic for resume screening.

## Features

- Single resume analysis with overall match score
- Batch candidate ranking and comparison
- Skill extraction and categorization
- Experience and education detection
- ML-driven similarity scoring using TF-IDF and cosine similarity
- Skill taxonomy across programming, web frameworks, data/ML, cloud/devops, databases, and soft skills

## Technology Stack

- Python 3
- Flask
- Flask-CORS
- scikit-learn
- NumPy
- HTML/CSS/JavaScript frontend

## API Endpoints

### `POST /analyze`
Analyze one resume against a job description.

Request body:
```json
{
  "resume": "<resume text>",
  "job_description": "<job description text>"
}
```

Response includes:
- `overall_score`
- `cosine_similarity`
- `skill_match_ratio`
- `experience_score`
- `matched_skills`
- `missing_skills`
- `bonus_skills`
- `education`
- `recommendation`

### `POST /batch_analyze`
Analyze multiple resumes against a single job description.

Request body:
```json
{
  "resumes": [
    {"name": "Alice", "text": "<resume text>"},
    {"name": "Bob", "text": "<resume text>"}
  ],
  "job_description": "<job description text>"
}
```

Response includes sorted `candidates` with ranking information.

### `POST /extract_skills`
Extract categorized skills from arbitrary text.

Request body:
```json
{
  "text": "<text to analyze>"
}
```

Response includes grouped skills and total count.

### `GET /health`
Check that the backend is running.

Response:
```json
{"status": "ok", "model": "TF-IDF + Cosine Similarity"}
```

## Setup

1. Install Python dependencies:

```bash
pip install flask flask-cors scikit-learn numpy
```

2. Run the backend server:

```bash
python "Backend app.py"
```

3. Open `Resume_screener.HTML` in your browser.

> Note: The frontend is a static HTML file and can be opened directly. If you want to connect it to the backend, update the JavaScript fetch calls in the HTML as needed.

## Usage

- Paste a resume and a job description into the single candidate tab to get a quick match score.
- Add multiple candidate entries in the batch tab to rank candidates automatically.
- Use the skill extractor tab to identify technical and soft skills from any text.

## Notes

- The backend uses a simple keyword-based skill extractor plus TF-IDF similarity.
- Resume and job text are tokenized and normalized before scoring.
- The frontend contains a matching JavaScript implementation of the same scoring logic.

## License

This project is provided as-is for demonstration and prototyping.
