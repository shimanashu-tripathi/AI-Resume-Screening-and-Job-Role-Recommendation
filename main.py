import math
import re
from collections import Counter
from typing import Optional
import pymupdf
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AI Resume Screener API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SKILL_SUGGESTIONS = {
    "python": "Practice data structures and scripting, and build 2 automation or API mini-projects on GitHub.",
    "machine learning": "Learn supervised/unsupervised algorithms and build an end-to-end classification or regression project.",
    "scikit-learn": "Implement model pipelines, train-test splits, and cross-validation using Scikit-Learn datasets.",
    "tensorflow": "Build and train a basic neural network or image classifier using Keras/TensorFlow.",
    "pytorch": "Learn tensor operations and build a custom neural network training loop in PyTorch.",
    "sql": "Master SELECT, JOINs, GROUP BY, and subqueries using PostgreSQL or MySQL sample databases.",
    "nlp": "Build a text classification or sentiment analysis pipeline using tokenization and TF-IDF/embeddings.",
    "git": "Create a GitHub account, practice commit/branch/merge workflows, and push all your code repositories.",
    "javascript": "Master ES6+ syntax, DOM manipulation, and asynchronous fetch/promises.",
    "react": "Build a component-based single-page app using React hooks (useState, useEffect) and API integration.",
    "node.js": "Create a backend server with Express.js and connect it to a database.",
    "html": "Practice semantic HTML5 tags, forms, and accessible page structure.",
    "css": "Learn Flexbox, CSS Grid, and responsive media queries for mobile-friendly layouts.",
    "rest api": "Design CRUD endpoints (GET, POST, PUT, DELETE) and test JSON responses.",
    "pandas": "Practice cleaning CSV datasets, handling missing values, and grouping data with DataFrames.",
    "excel": "Learn VLOOKUP/XLOOKUP, Pivot Tables, and conditional formatting for data summaries.",
    "power bi": "Build an interactive business dashboard connecting multiple tables with DAX measures.",
    "tableau": "Create visual stories, filters, and calculated fields on public datasets.",
    "statistics": "Review probability distributions, hypothesis testing, mean/variance, and correlation."
}

DEFAULT_ROLES = {
    "Machine Learning Engineer": {
        "description": "Build and deploy ML models, NLP pipelines, deep learning architectures, and scalable data workflows in Python.",
        "required_skills": ["python", "machine learning", "scikit-learn", "tensorflow", "pytorch", "sql", "nlp", "git"]
    },
    "Full-Stack Web Developer": {
        "description": "Develop responsive frontend interfaces and RESTful backend APIs with modern JavaScript frameworks and databases.",
        "required_skills": ["javascript", "react", "node.js", "html", "css", "sql", "git", "rest api"]
    },
    "Data Analyst": {
        "description": "Analyze business datasets, build interactive dashboards, write complex SQL queries, and perform statistical modeling.",
        "required_skills": ["python", "sql", "pandas", "excel", "power bi", "tableau", "statistics"]
    }
}

def extract_text(pdf_bytes: bytes) -> str:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    raw = " ".join([page.get_text() for page in doc])
    cleaned = re.sub(r"[^a-zA-Z0-9\s\+\#\.]", " ", raw.lower())
    return re.sub(r"\s+", " ", cleaned).strip()

def compute_cosine_similarity(text1: str, text2: str) -> float:
    words1 = Counter(text1.split())
    words2 = Counter(text2.split())
    common = set(words1.keys()) & set(words2.keys())
    dot_product = sum(words1[w] * words2[w] for w in common)
    norm1 = math.sqrt(sum(v * v for v in words1.values()))
    norm2 = math.sqrt(sum(v * v for v in words2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return (dot_product / (norm1 * norm2)) * 100

def evaluate_role(resume_text: str, role_data: dict) -> dict:
    semantic_score = compute_cosine_similarity(resume_text, role_data["description"].lower())

    req_skills = [s.strip().lower() for s in role_data["required_skills"] if s.strip()]
    matched = [s for s in req_skills if re.search(rf"\b{re.escape(s)}\b", resume_text)]
    missing = [s for s in req_skills if s not in matched]

    skill_score = (len(matched) / len(req_skills)) * 100 if req_skills else 0
    final_score = round((0.7 * skill_score) + (0.3 * semantic_score), 1)
    points_per_skill = round(70 / len(req_skills), 1) if req_skills else 0

    suggestions = [
        {
            "skill": s,
            "tip": SKILL_SUGGESTIONS.get(s, f"Build a hands-on mini-project using {s} and highlight it on your resume."),
            "score_boost": f"+{points_per_skill}%"
        }
        for s in missing
    ]

    explanation = (
        f"Matched {len(matched)}/{len(req_skills)} required skills ({round(skill_score, 1)}% skill fit) "
        f"and {round(semantic_score, 1)}% job description alignment."
    )

    return {
        "final_score": final_score,
        "skill_score": round(skill_score, 1),
        "semantic_score": round(semantic_score, 1),
        "matched_skills": matched,
        "missing_skills": missing,
        "suggestions": suggestions,
        "explanation": explanation,
    }

@app.post("/api/screen")
async def screen_resume(
    file: UploadFile = File(...),
    company_role: Optional[str] = Form(None),
    company_skills: Optional[str] = Form(None),
    company_jd: Optional[str] = Form(None)
):
    pdf_bytes = await file.read()
    resume_text = extract_text(pdf_bytes)

    roles_to_evaluate = {}

    # Agar company ne apne required skills dale hain toh pehle unhe evaluate karein
    if company_skills and company_skills.strip():
        role_title = company_role.strip() if (company_role and company_role.strip()) else "Company Custom Role"
        skills_list = [s.strip() for s in company_skills.split(",") if s.strip()]
        jd_text = company_jd.strip() if (company_jd and company_jd.strip()) else " ".join(skills_list)
        roles_to_evaluate[role_title] = {
            "description": jd_text,
            "required_skills": skills_list
        }
    else:
        roles_to_evaluate = DEFAULT_ROLES

    recommendations = []
    for role, data in roles_to_evaluate.items():
        metrics = evaluate_role(resume_text, data)
        recommendations.append({"role": role, **metrics})

    recommendations.sort(key=lambda x: x["final_score"], reverse=True)
    return {"filename": file.filename, "recommendations": recommendations}

if '_name_' == "_main_":
    uvicorn.run(app, host="0.0.0.0", port=8000)