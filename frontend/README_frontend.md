# DeepCareerMatch — Frontend

> **A zero-dependency, single-file React 18 SPA** for the Deep Learning Career Matching Portal.  
> No Node.js, no npm, no build step required.

---

## Quick Start

### Option A — With Live Backend + FAISS (Full Mode)

1. **Start the FastAPI backend** from the project root:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

2. **Open the frontend** in any browser:
   ```
   frontend/index.html
   ```

3. Check the green **Backend Online (`best_model_dim64.pth`)** badge on Home, submit a profile, view live FAISS recommendations, or open the **Analytics** and **Admin** tabs.

---

### Option B — Demo Mode (Offline)

Open `frontend/index.html` directly in any browser without running the backend:
- **Submit Profile** automatically falls back to simulated demo matches if port 8000 is unreachable.
- **Analytics** displays the cached verified Review 4 benchmark numbers.

---

## App Tabs (6 Tabs — Review 4 Complete)

| Tab | Description |
|---|---|
| **Home** | Hero section, live `/health` status indicator, 800-profile / 64-dim / Triplet stats |
| **Submit Profile** | Full student profile form mapped to `ProfileSubmit` schema |
| **Results** | Top-5 matched seniors, similarity bars, millisecond latency badge (`FAISS IndexFlatIP`), missing skills, roadmap |
| **Analytics** | Live 5-architecture comparison, per-role breakdown, fairness audit, and FAISS latency scaling from `/api/analytics` |
| **Admin** | HMAC-JWT Admin login (`admin` / `aditya@2027`), 800-profile SQLite directory, live senior onboarding into FAISS |
| **About** | Project overview, 22-dim feature vector, 5-model benchmark table, links |

---

## API Integration (`POST http://localhost:8000/api/profiles/submit`)

```json
{
  "name": "Lokesh Reddy",
  "student_id": "20BCE7890",
  "cgpa": 8.5,
  "backlogs": 0,
  "internship": true,
  "num_projects": 3,
  "dsa_rating": 2,
  "python_skill": true,
  "java_skill": false,
  "javascript_skill": false,
  "react_skill": false,
  "nodejs_skill": false,
  "sql_skill": true,
  "mongodb_skill": false,
  "cloud_skill": false,
  "ml_skill": true,
  "num_certifications": 2,
  "target_role": "Data Science",
  "prep_duration_months": 6,
  "is_senior": false
}
```

Response includes `profile_id`, `matches` (top 5), `missing_skills`, `recommended_path`, `inference_time_ms`, and `search_backend`.

---

## Academic Information

| Field | Value |
|---|---|
| University | Aditya University |
| Department | Computer Science & Engineering |
| Programme | B.Tech — Final Year Project |
| Year | 2026–2027 (Review 4 — 100% Complete) |
| GitHub | [ramalokeshreddyp/career-metric](https://github.com/ramalokeshreddyp/career-metric) |
