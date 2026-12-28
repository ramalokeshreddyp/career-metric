"""
main.py
-------
FastAPI application entry point for the DeepCareerMatch backend.

Run with:
    uvicorn backend.main:app --reload --port 8000

API docs: http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
import json
import logging
import os
import sys
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

# Support running from either project root (`uvicorn backend.main:app`)
# or inside `backend/` (`uvicorn main:app`).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.database import StudentProfile, SessionLocal, get_db, create_tables
from backend.auth import (
    ADMIN_USERNAME,
    ADMIN_PASSWORD,
    TOKEN_TTL_SECONDS,
    create_access_token,
    require_admin,
)
from backend.schemas import (
    ProfileSubmit,
    ProfileSubmitResponse,
    ProfileResponse,
    PaginatedProfilesResponse,
    RecommendationResponse,
    TopMatch,
    StatsResponse,
    AdminLoginRequest,
    AdminLoginResponse,
)
from backend.ml_engine import engine as ml_engine, TARGET_ROLES, CSV_PATH

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("main")


# ── Lifespan (Startup / Shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Create DB tables, seed 800 senior profiles, and warm up the ML + FAISS engine."""
    logger.info("Creating database tables ...")
    create_tables()
    _seed_seniors_if_empty()
    logger.info("Warming up ML + FAISS engine ...")
    try:
        ml_engine._load()
        logger.info("ML engine ready (FAISS=%s).", ml_engine.faiss_enabled)
    except Exception as exc:
        logger.warning("ML engine warm-up failed (will retry on first request): %s", exc)
    yield


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="DeepCareerMatch API",
    description="Career profile matching powered by deep learning triplet embeddings and FAISS.",
    version="1.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
# Allow file:// (null origin) and any localhost dev server during demos.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Database Seeding ──────────────────────────────────────────────────────────
def _seed_seniors_if_empty() -> None:
    """Seed SQLite with historical senior profiles from student_profiles.csv if no seniors exist."""
    import pandas as pd

    if not os.path.exists(CSV_PATH):
        return
    db = SessionLocal()
    try:
        senior_count = db.query(StudentProfile).filter(StudentProfile.is_senior.is_(True)).count()
        if senior_count > 0:
            return
        df = pd.read_csv(CSV_PATH)
        existing_ids = {row[0] for row in db.query(StudentProfile.student_id).all()}
        to_insert = []
        for _, r in df.iterrows():
            sid = str(r["student_id"])
            if sid in existing_ids:
                continue
            to_insert.append(
                StudentProfile(
                    name=f"Senior {sid}",
                    student_id=sid,
                    cgpa=float(r["cgpa"]),
                    backlogs=int(r["backlogs"]),
                    internship=bool(int(r["internship"])),
                    num_projects=int(r["num_projects"]),
                    dsa_rating=int(r["dsa_rating"]),
                    python_skill=bool(int(r["python_skill"])),
                    java_skill=bool(int(r["java_skill"])),
                    javascript_skill=bool(int(r["javascript_skill"])),
                    react_skill=bool(int(r["react_skill"])),
                    nodejs_skill=bool(int(r["nodejs_skill"])),
                    sql_skill=bool(int(r["sql_skill"])),
                    mongodb_skill=bool(int(r["mongodb_skill"])),
                    cloud_skill=bool(int(r["cloud_skill"])),
                    ml_skill=bool(int(r["ml_skill"])),
                    num_certifications=int(r["num_certifications"]),
                    target_role=str(r["target_role"]),
                    prep_duration_months=int(r["prep_duration_months"]),
                    is_senior=True,
                    outcome=str(r["outcome"]),
                )
            )
        if to_insert:
            db.bulk_save_objects(to_insert)
            db.commit()
            logger.info("Seeded %d historical senior profiles into SQLite.", len(to_insert))
    finally:
        db.close()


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
    return {
        "message": "DeepCareerMatch API",
        "version": "1.0",
        "status": "running",
        "embedding_dim": ml_engine.embedding_dim,
        "corpus_size": len(ml_engine._train_df) if ml_engine._train_df is not None else 0,
    }


@app.get("/health", tags=["Health"])
def health():
    """Alias health endpoint returning ML engine status, FAISS flag, and corpus metadata."""
    try:
        ml_engine._ensure_loaded()
        loaded = True
    except Exception:
        loaded = False
    return {
        "status": "ok" if loaded else "degraded",
        "model": os.path.basename(ml_engine.model_path),
        "embedding_dim": ml_engine.embedding_dim,
        "faiss_enabled": ml_engine.faiss_enabled,
        "profiles_indexed": len(ml_engine._train_df) if ml_engine._train_df is not None else 0,
    }


@app.get("/api/analytics", tags=["Stats"])
def get_analytics():
    """Return full Review 4 analytics: extended model comparisons, role breakdown, fairness, and FAISS latency."""
    paths = {
        "extended": os.path.join(_PROJECT_ROOT, "results", "extended_results.json"),
        "latency": os.path.join(_PROJECT_ROOT, "results", "latency_benchmark.json"),
        "ablation": os.path.join(_PROJECT_ROOT, "results", "ablation_results.json"),
        "statistical_tests": os.path.join(_PROJECT_ROOT, "results", "statistical_tests.json"),
        "evaluation_r3": os.path.join(_PROJECT_ROOT, "results", "evaluation_results_r3.json"),
    }
    data = {}
    for key, path in paths.items():
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data[key] = json.load(f)
    return data


@app.post("/api/admin/login", response_model=AdminLoginResponse, tags=["Admin"])
def admin_login(body: AdminLoginRequest):
    """Issue a signed JWT bearer token for admin operations."""
    if body.username != ADMIN_USERNAME or body.password != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid admin credentials")
    token = create_access_token(subject=body.username, role="admin")
    return AdminLoginResponse(
        access_token=token,
        username=body.username,
        expires_in=TOKEN_TTL_SECONDS,
    )


@app.post("/api/admin/profiles", response_model=ProfileSubmitResponse, tags=["Admin"])
def admin_add_senior_profile(
    body: ProfileSubmit,
    db: Session = Depends(get_db),
    _claims: dict = Depends(require_admin),
):
    """Protected admin endpoint to register a senior profile and immediately index it in FAISS."""
    body_copy = body.model_copy(update={"is_senior": True, "outcome": body.outcome or "Placed"})
    resp = submit_profile(body_copy, db)
    profile = db.query(StudentProfile).filter(StudentProfile.id == resp.profile_id).first()
    if profile is not None:
        ml_engine.add_to_corpus(_orm_to_dict(profile))
    return ProfileSubmitResponse(
        profile_id=resp.profile_id,
        message="Senior profile added and indexed in FAISS",
        recommendations=None,
        matches=None,
        missing_skills=[],
        recommended_path="",
    )


@app.get("/api/roles", tags=["Stats"])
def list_roles():
    """Return the supported target career roles."""
    return {"roles": TARGET_ROLES}


@app.get("/api/metrics", tags=["Stats"])
def get_metrics():
    """Return Review 3 evaluation and statistical significance metrics."""
    r3_path = os.path.join(_PROJECT_ROOT, "results", "evaluation_results_r3.json")
    stat_path = os.path.join(_PROJECT_ROOT, "results", "statistical_tests.json")
    payload = {}
    if os.path.exists(r3_path):
        with open(r3_path, encoding="utf-8") as f:
            payload["evaluation"] = json.load(f)
    if os.path.exists(stat_path):
        with open(stat_path, encoding="utf-8") as f:
            payload["statistical_tests"] = json.load(f)
    if not payload:
        raise HTTPException(status_code=404, detail="Evaluation metrics files not found.")
    return payload


# -- POST /api/profiles/submit -------------------------------------------------

@app.post("/api/profiles/submit", response_model=ProfileSubmitResponse, tags=["Profiles"])
def submit_profile(body: ProfileSubmit, db: Session = Depends(get_db)):
    """
    Submit a student profile (creates or updates existing student_id).

    - Saves the profile to SQLite.
    - For juniors (is_senior=False): immediately runs ML recommendations.
    - Returns profile_id, matches, missing_skills, and recommended_path.
    """
    existing = db.query(StudentProfile).filter(
        StudentProfile.student_id == body.student_id
    ).first()

    if existing:
        existing.name = body.name
        existing.cgpa = body.cgpa
        existing.backlogs = body.backlogs
        existing.internship = body.internship
        existing.num_projects = body.num_projects
        existing.dsa_rating = body.dsa_rating
        existing.python_skill = body.python_skill
        existing.java_skill = body.java_skill
        existing.javascript_skill = body.javascript_skill
        existing.react_skill = body.react_skill
        existing.nodejs_skill = body.nodejs_skill
        existing.sql_skill = body.sql_skill
        existing.mongodb_skill = body.mongodb_skill
        existing.cloud_skill = body.cloud_skill
        existing.ml_skill = body.ml_skill
        existing.num_certifications = body.num_certifications
        existing.target_role = body.target_role
        existing.prep_duration_months = body.prep_duration_months
        existing.is_senior = body.is_senior
        existing.outcome = body.outcome
        profile = existing
        msg = "Profile updated"
    else:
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
        msg = "Profile submitted"

    db.commit()
    db.refresh(profile)

    recommendations = None
    missing_skills = []
    recommended_path = ""
    inference_ms = None
    search_backend = None
    if not body.is_senior:
        try:
            rec = ml_engine.get_recommendations(_orm_to_dict(profile), top_k=5)
            recommendations = rec.get("top_matches", [])
            missing_skills = rec.get("missing_skills", [])
            recommended_path = rec.get("recommended_path", "")
            inference_ms = rec.get("inference_time_ms")
            search_backend = rec.get("search_backend")
        except Exception as exc:
            logger.error("Recommendation failed for profile %d: %s", profile.id, exc)
            recommendations = []

    return ProfileSubmitResponse(
        profile_id=profile.id,
        message=msg,
        recommendations=recommendations,
        matches=recommendations,
        missing_skills=missing_skills,
        recommended_path=recommended_path,
        inference_time_ms=inference_ms,
        search_backend=search_backend,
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
            target_role=m.get("target_role", m["role"]),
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
        inference_time_ms=rec.get("inference_time_ms"),
        search_backend=rec.get("search_backend"),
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
