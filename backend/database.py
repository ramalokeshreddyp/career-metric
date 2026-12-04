"""
database.py
-----------
SQLAlchemy setup and ORM model for the DeepCareerMatch backend.

Database: SQLite (file: backend/career_match.db)
"""

import os
from sqlalchemy import create_engine, Column, Integer, Float, Boolean, String, Text
from sqlalchemy.orm import declarative_base, sessionmaker, Session

# ── Database URL ──────────────────────────────────────────────────────────────
_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "career_match.db")
DATABASE_URL = f"sqlite:///{_DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},  # Required for SQLite + FastAPI
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ── ORM Model ─────────────────────────────────────────────────────────────────

class StudentProfile(Base):
    """ORM model representing a student career profile stored in SQLite."""

    __tablename__ = "student_profiles"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)

    # Identity
    name = Column(String(128), nullable=False)
    student_id = Column(String(64), unique=True, index=True, nullable=False)

    # Academic
    cgpa = Column(Float, nullable=False)
    backlogs = Column(Integer, default=0)

    # Experience / Projects
    internship = Column(Boolean, default=False)
    num_projects = Column(Integer, default=0)

    # DSA rating: 0 = None, 1 = Basic, 2 = Intermediate, 3 = Advanced
    dsa_rating = Column(Integer, default=0)

    # Skills (boolean flags)
    python_skill = Column(Boolean, default=False)
    java_skill = Column(Boolean, default=False)
    javascript_skill = Column(Boolean, default=False)
    react_skill = Column(Boolean, default=False)
    nodejs_skill = Column(Boolean, default=False)
    sql_skill = Column(Boolean, default=False)
    mongodb_skill = Column(Boolean, default=False)
    cloud_skill = Column(Boolean, default=False)
    ml_skill = Column(Boolean, default=False)

    # Certifications & Preparation
    num_certifications = Column(Integer, default=0)
    prep_duration_months = Column(Integer, default=1)

    # Career target
    target_role = Column(String(64), nullable=False)

    # Profile type
    is_senior = Column(Boolean, default=False)

    # Only populated for seniors
    outcome = Column(String(64), nullable=True)


# ── Dependency & Table Management ─────────────────────────────────────────────

def get_db():
    """FastAPI dependency that yields a DB session and ensures it is closed."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables():
    """Create all tables defined via Base metadata (idempotent)."""
    Base.metadata.create_all(bind=engine)
