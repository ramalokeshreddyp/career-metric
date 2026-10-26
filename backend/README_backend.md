# DeepCareerMatch — Backend

FastAPI backend wrapping the trained PyTorch career-matching model.

## Prerequisites

- Python 3.9+
- Trained model at `models/best_model.pth`
- Dataset at `data/student_profiles.csv`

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
| GET | `/` | Health check |
| POST | `/api/profiles/submit` | Submit a student profile |
| GET | `/api/profiles/recommendations/{id}` | Get top-5 ML recommendations |
| GET | `/api/profiles/all` | List all profiles (paginated) |
| GET | `/api/profiles/{id}` | Get a single profile |
| GET | `/api/stats` | Dataset statistics |
| DELETE | `/api/profiles/{id}` | Delete a profile |

## Database

SQLite file created automatically at `backend/career_match.db`.  
No external database setup required.

## Project Layout

```
4-2PROJECT/
  backend/
    main.py                  # FastAPI app + all endpoints
    database.py              # SQLAlchemy models + session
    schemas.py               # Pydantic request/response models
    ml_engine.py             # MLEngine singleton (wraps PyTorch model)
    requirements_backend.txt
    README_backend.md
  src/
    model.py                 # ProfileEncoder (PyTorch)
    preprocessing.py         # StudentProfileEncoder
    recommend.py             # get_recommendations()
  models/
    best_model.pth           # Trained weights
  data/
    student_profiles.csv     # 500 senior profiles (corpus)
```
