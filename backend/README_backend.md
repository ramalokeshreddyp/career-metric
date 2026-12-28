# DeepCareerMatch — Backend

FastAPI backend wrapping the trained PyTorch Triplet Network (`dim=64`) and FAISS vector index.

## Prerequisites

- Python 3.9+
- Trained model at `models/best_model_dim64.pth` (falls back to `models/best_model.pth`)
- Dataset at `data/student_profiles.csv` (800 profiles)

## Installation

```powershell
cd C:\Users\lokes\Desktop\4-2PROJECT
pip install -r backend/requirements_backend.txt
```

## Running the Server

```powershell
cd C:\Users\lokes\Desktop\4-2PROJECT
uvicorn backend.main:app --reload --port 8000
```

The server listens on **http://localhost:8000**  
Interactive API docs: **http://localhost:8000/docs**  
ReDoc: **http://localhost:8000/redoc**

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` and `/health` | Health check + loaded model, dim, FAISS status, indexed count |
| POST | `/api/profiles/submit` | Submit/upsert junior profile -> top-5 FAISS matches + skill gaps + roadmap + latency |
| GET | `/api/profiles/recommendations/{id}` | Get top-5 ML+FAISS recommendations for stored profile |
| GET | `/api/profiles/all` | List all profiles (paginated, auto-seeded with 800 seniors) |
| GET | `/api/profiles/{id}` | Get a single profile |
| GET | `/api/stats` | Dataset & SQLite statistics |
| GET | `/api/roles` | Supported 7 career pathways |
| GET | `/api/metrics` | Review 3 evaluation & statistical test JSON |
| GET | `/api/analytics` | Review 4 extended benchmarks, fairness audit, and FAISS latency |
| POST | `/api/admin/login` | Issue HMAC-SHA256 JWT bearer token (`admin` / `aditya@2027`) |
| POST | `/api/admin/profiles` | Protected admin endpoint to add senior profile + hot-index in FAISS |
| DELETE | `/api/profiles/{id}` | Delete a profile |

## Database

SQLite file created automatically at `backend/career_match.db` and seeded idempotently with all 800 senior profiles on startup.

## Project Layout

```
4-2PROJECT/
  backend/
    main.py                  # FastAPI app + all endpoints + DB seeding
    auth.py                  # HMAC-SHA256 JWT authentication
    database.py              # SQLAlchemy models + session
    schemas.py               # Pydantic v2 request/response models
    ml_engine.py             # MLEngine singleton (PyTorch + FAISS IndexFlatIP)
    requirements_backend.txt
    README_backend.md
  src/
    model.py                 # ProfileEncoder (PyTorch)
    preprocessing.py         # StudentProfileEncoder (22-dim)
    faiss_index.py           # FaissProfileIndex wrapper
  models/
    best_model_dim64.pth     # Production Review 3/4 weights (dim=64)
  data/
    student_profiles.csv     # 800 student profiles (corpus)
```
