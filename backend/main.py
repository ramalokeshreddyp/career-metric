"""
main.py
-------
FastAPI application entry point for the DeepCareerMatch backend.

Run with:
    uvicorn backend.main:app --reload --port 8000

API docs: http://localhost:8000/docs
"""

import logging
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.database import StudentProfile, get_db, create_tables
from backend.schemas import (
    ProfileSubmit,
    ProfileSubmitResponse,
    ProfileResponse,
    PaginatedProfilesResponse,
    RecommendationResponse,
    TopMatch,
    StatsResponse,
)
from backend.ml_engine import engine as ml_engine

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("main")

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="DeepCareerMatch API",
    description="Career profile matching powered by deep learning triplet embeddings.",
    version="1.0",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
def on_startup():
    """Create DB tables and warm up the ML engine on startup."""
    logger.info("Creating database tables ...")
    create_tables()
    logger.info("Warming up ML engine ...")
    try:
        ml_engine._load()
        logger.info("ML engine ready.")
    except Exception as exc:
        logger.warning("ML engine warm-up failed (will retry on first request): %s", exc)


# ── Helper ────────────────────────────────────────────────────────────────────

def _orm_to_dict(profile: StudentProfile) -> dict:
    """Convert an ORM StudentProfile instance to a plain dict for the ML engine."""
    return {
        "student_id":          profile.student_id,
        "cgpa":                profile.cgpa,
        "backlogs":            profile.backlogs,
        "internship":          int(profile.internship),
        "num_projects":        profile.num_projects,
        "dsa_rating":          profile.dsa_rating,
        "python_skill":        int(profile.python_skill),
        "java_skill":          int(profile.java_skill),
        "javascript_skill":    int(profile.javascript_skill),
        "react_skill":         int(profile.react_skill),
        "nodejs_skill":        int(profile.nodejs_skill),
        "sql_skill":           int(profile.sql_skill),
        "mongodb_skill":       int(profile.mongodb_skill),
        "cloud_skill":         int(profile.cloud_skill),
        "ml_skill":            int(profile.ml_skill),
        "num_certifications":  profile.num_certifications,
        "target_role":         profile.target_role,
        "prep_duration_months": profile.prep_duration_months,
        "outcome":             profile.outcome or "Unknown",
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """Health check endpoint."""
    return {"message": "DeepCareerMatch API", "version": "1.0", "status": "running"}


# -- POST /api/profiles/submit -------------------------------------------------

@app.post("/api/profiles/submit", response_model=ProfileSubmitResponse, tags=["Profiles"])
def submit_profile(body: ProfileSubmit, db: Session = Depends(get_db)):
    """
    Submit a student profile.

    - Saves the profile to SQLite.
    - For juniors (is_senior=False): immediately runs ML recommendations.
    - Returns profile_id, a success message, and optional recommendations list.
    """
    # Check for duplicate student_id
    existing = db.query(StudentProfile).filter(
        StudentProfile.student_id == body.student_id
    ).first()
    if existing:
        raise HTTPException(
            status_code=400,
            detail=f"Profile with student_id '{body.student_id}' already exists (id={existing.id})."
        )

    # Persist to DB
    profile = StudentProfile(
        name=body.name,
        student_id=body.student_id,
        cgpa=body.cgpa,
        backlogs=body.backlogs,
        internship=body.internship,
        num_projects=body.num_projects,
        dsa_rating=body.dsa_rating,
        python_skill=body.python_skill,
        java_skill=body.java_skill,
        javascript_skill=body.javascript_skill,
        react_skill=body.react_skill,
        nodejs_skill=body.nodejs_skill,
        sql_skill=body.sql_skill,
        mongodb_skill=body.mongodb_skill,
        cloud_skill=body.cloud_skill,
        ml_skill=body.ml_skill,
        num_certifications=body.num_certifications,
        target_role=body.target_role,
        prep_duration_months=body.prep_duration_months,
        is_senior=body.is_senior,
        outcome=body.outcome,
    )
    db.add(profile)
    db.commit()
    db.refresh(profile)

    recommendations = None
    if not body.is_senior:
        try:
            rec = ml_engine.get_recommendations(_orm_to_dict(profile), top_k=5)
            recommendations = rec.get("top_matches", [])
        except Exception as exc:
            logger.error("Recommendation failed for profile %d: %s", profile.id, exc)
            recommendations = []

    return ProfileSubmitResponse(
        profile_id=profile.id,
        message="Profile submitted",
        recommendations=recommendations,
    )


# -- GET /api/profiles/recommendations/{profile_id} ----------------------------

@app.get(
    "/api/profiles/recommendations/{profile_id}",
    response_model=RecommendationResponse,
    tags=["Profiles"],
)
def get_recommendations(profile_id: int, db: Session = Depends(get_db)):
    """
    Retrieve top-5 ML-powered career recommendations for a stored profile.

    Returns matched senior profiles, missing skills, and an actionable career path.
    """
    profile = db.query(StudentProfile).filter(StudentProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail=f"Profile {profile_id} not found.")

    try:
        rec = ml_engine.get_recommendations(_orm_to_dict(profile), top_k=5)
    except Exception as exc:
        logger.error("ML recommendation error for profile %d: %s", profile_id, exc)
        raise HTTPException(status_code=500, detail=f"ML engine error: {exc}")

    top_matches = [
        TopMatch(
            student_id=m["student_id"],
            similarity=m["similarity"],
            role=m["role"],
            outcome=m["outcome"],
            cgpa=m["cgpa"],
        )
        for m in rec.get("top_matches", [])
    ]

    return RecommendationResponse(
        profile_id=profile_id,
        top_matches=top_matches,
        missing_skills=rec.get("missing_skills", []),
        recommended_path=rec.get("recommended_path", ""),
    )


# -- GET /api/profiles/all -----------------------------------------------------

@app.get("/api/profiles/all", response_model=PaginatedProfilesResponse, tags=["Profiles"])
def list_profiles(
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    limit: int = Query(20, ge=1, le=200, description="Items per page"),
    db: Session = Depends(get_db),
):
    """Return all profiles with pagination."""
    total = db.query(StudentProfile).count()
    offset = (page - 1) * limit
    profiles = (
        db.query(StudentProfile)
        .order_by(StudentProfile.id)
        .offset(offset)
        .limit(limit)
        .all()
    )
    return PaginatedProfilesResponse(total=total, profiles=profiles)


# -- GET /api/profiles/{profile_id} --------------------------------------------

@app.get("/api/profiles/{profile_id}", response_model=ProfileResponse, tags=["Profiles"])
def get_profile(profile_id: int, db: Session = Depends(get_db)):
    """Return a single profile by database ID."""
    profile = db.query(StudentProfile).filter(StudentProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail=f"Profile {profile_id} not found.")
    return profile


# -- GET /api/stats ------------------------------------------------------------

@app.get("/api/stats", response_model=StatsResponse, tags=["Stats"])
def get_stats(db: Session = Depends(get_db)):
    """Return aggregate statistics about the stored profiles."""
    total = db.query(StudentProfile).count()
    seniors = db.query(StudentProfile).filter(StudentProfile.is_senior.is_(True)).count()
    juniors = total - seniors
    placed = (
        db.query(StudentProfile)
        .filter(StudentProfile.outcome == "Placed")
        .count()
    )

    # Role distribution across all stored profiles
    all_profiles = db.query(StudentProfile).all()
    roles: dict = {}
    for p in all_profiles:
        role = p.target_role or "Unknown"
        roles[role] = roles.get(role, 0) + 1

    return StatsResponse(
        total_profiles=total,
        total_seniors=seniors,
        total_juniors=juniors,
        placed_count=placed,
        roles_distribution=roles,
    )


# -- DELETE /api/profiles/{profile_id} -----------------------------------------

@app.delete("/api/profiles/{profile_id}", tags=["Profiles"])
def delete_profile(profile_id: int, db: Session = Depends(get_db)):
    """Delete a profile by database ID."""
    profile = db.query(StudentProfile).filter(StudentProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail=f"Profile {profile_id} not found.")
    db.delete(profile)
    db.commit()
    return {"message": f"Profile {profile_id} deleted successfully."}
