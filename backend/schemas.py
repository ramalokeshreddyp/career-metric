"""
schemas.py
----------
Pydantic request/response models for the DeepCareerMatch API.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


# ── Request Schemas ───────────────────────────────────────────────────────────

class ProfileSubmit(BaseModel):
    """Request body for POST /api/profiles/submit"""

    name: str = Field(..., description="Student full name")
    student_id: str = Field(..., description="Unique student identifier")

    # Academic
    cgpa: float = Field(..., ge=0.0, le=10.0, description="CGPA on a 10-point scale")
    backlogs: int = Field(0, ge=0, description="Number of academic backlogs")

    # Experience
    internship: bool = Field(False, description="Has completed at least one internship")
    num_projects: int = Field(0, ge=0, description="Number of projects completed")

    # DSA
    dsa_rating: int = Field(0, ge=0, le=3, description="DSA proficiency: 0=None 1=Basic 2=Intermediate 3=Advanced")

    # Skills
    python_skill: bool = False
    java_skill: bool = False
    javascript_skill: bool = False
    react_skill: bool = False
    nodejs_skill: bool = False
    sql_skill: bool = False
    mongodb_skill: bool = False
    cloud_skill: bool = False
    ml_skill: bool = False

    # Certifications & Prep
    num_certifications: int = Field(0, ge=0)
    target_role: str = Field(..., description="Desired career role")
    prep_duration_months: int = Field(1, ge=0, description="Months of preparation so far")

    # Profile type
    is_senior: bool = Field(False, description="True if the student has already graduated/placed")
    outcome: Optional[str] = Field(
        None,
        description="Placement outcome for seniors: Placed / Not Placed / Higher Studies"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "Alice Kumar",
                "student_id": "CS2024001",
                "cgpa": 8.5,
                "backlogs": 0,
                "internship": True,
                "num_projects": 3,
                "dsa_rating": 2,
                "python_skill": True,
                "java_skill": False,
                "javascript_skill": True,
                "react_skill": True,
                "nodejs_skill": False,
                "sql_skill": True,
                "mongodb_skill": False,
                "cloud_skill": False,
                "ml_skill": True,
                "num_certifications": 2,
                "target_role": "Data Science",
                "prep_duration_months": 6,
                "is_senior": False,
            }
        }
    )


# ── Response Schemas ──────────────────────────────────────────────────────────

class TopMatch(BaseModel):
    """A single senior profile match with similarity score."""
    student_id: str
    similarity: float
    role: str
    target_role: Optional[str] = None
    outcome: str
    cgpa: float


class RecommendationResponse(BaseModel):
    """Response body for GET /api/profiles/recommendations/{profile_id}"""
    profile_id: int
    top_matches: List[TopMatch]
    missing_skills: List[str]
    recommended_path: str
    inference_time_ms: Optional[float] = None
    search_backend: Optional[str] = None


class ProfileSubmitResponse(BaseModel):
    """Response body for POST /api/profiles/submit"""
    profile_id: int
    message: str
    recommendations: Optional[List[Dict[str, Any]]] = None
    matches: Optional[List[Dict[str, Any]]] = None
    missing_skills: List[str] = []
    recommended_path: str = ""
    inference_time_ms: Optional[float] = None
    search_backend: Optional[str] = None


class AdminLoginRequest(BaseModel):
    """Request body for POST /api/admin/login"""
    username: str
    password: str


class AdminLoginResponse(BaseModel):
    """Response body for POST /api/admin/login"""
    access_token: str
    token_type: str = "bearer"
    username: str
    expires_in: int


class ProfileResponse(BaseModel):
    """Full profile returned by GET /api/profiles/{profile_id}"""
    id: int
    name: str
    student_id: str
    cgpa: float
    backlogs: int
    internship: bool
    num_projects: int
    dsa_rating: int
    python_skill: bool
    java_skill: bool
    javascript_skill: bool
    react_skill: bool
    nodejs_skill: bool
    sql_skill: bool
    mongodb_skill: bool
    cloud_skill: bool
    ml_skill: bool
    num_certifications: int
    target_role: str
    prep_duration_months: int
    is_senior: bool
    outcome: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class PaginatedProfilesResponse(BaseModel):
    """Response body for GET /api/profiles/all"""
    total: int
    profiles: List[ProfileResponse]


class StatsResponse(BaseModel):
    """Response body for GET /api/stats"""
    total_profiles: int
    total_seniors: int
    total_juniors: int
    placed_count: int
    roles_distribution: Dict[str, int]
