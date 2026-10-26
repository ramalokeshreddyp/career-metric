# DeepCareerMatch — Frontend

> **A zero-dependency, single-file React SPA** for the Deep Learning Career Matching Portal.  
> No Node.js, no npm, no build step required.

---

## 🚀 Quick Start

### Option A — With Backend (Full Mode)

1. **Start the FastAPI backend** from the project root:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

2. **Open the frontend** — simply double-click or open in any browser:
   ```
   frontend/index.html
   ```

3. Fill in your profile on the **Submit Profile** tab and click **Find My Career Match**.

---

### Option B — Demo Mode (No Backend Needed)

Just open `frontend/index.html` in any browser.

If the backend is not running, the app **automatically falls back to Demo Mode** when you submit a profile:
- A warning banner is shown at the top of the Results tab.
- 5 realistic mock senior profiles are displayed with similarity scores.
- Skill gap analysis and a recommended path are shown.

> Demo Mode is perfect for offline presentations and professor demos.

---

## 📁 File Structure

```
frontend/
└── index.html          # Entire app — React + styles + logic, all in one file
```

The application uses:
- **React 18** via unpkg CDN
- **Babel Standalone** for in-browser JSX transpilation
- **No external CSS files** — all styles are inline in `<style>`

---

## 🖥️ Browser Compatibility

| Browser        | Support |
|----------------|---------|
| Chrome / Edge  | ✅ Full  |
| Firefox        | ✅ Full  |
| Safari         | ✅ Full  |
| IE 11          | ❌ No    |

---

## 🗂️ App Tabs

| Tab              | Description |
|------------------|-------------|
| **Home**         | Hero section, feature cards, stats bar |
| **Submit Profile** | Full student profile form — sliders, toggles, skill buttons |
| **Results**      | Top-5 matched seniors, similarity bars, skill gaps, roadmap |
| **About**        | Project description, algorithm explanation, benchmark table |

---

## 🔌 API Integration

The app calls a single endpoint:

```
POST http://localhost:8000/api/profiles/submit
Content-Type: application/json

{
  "name": "Lokesh Reddy",
  "student_id": "20BCE7890",
  "cgpa": 8.5,
  "backlogs": 0,
  "skills": ["Python", "ML", "SQL"],
  "dsa_rating": "Good",
  "internship": true,
  "projects": 3,
  "certifications": 2,
  "target_role": "Data Science",
  "prep_duration": 6
}
```

Expected response shape:
```json
{
  "matches": [
    {
      "student_id": "SR2021001",
      "target_role": "Data Science",
      "similarity": 0.921,
      "cgpa": 8.7,
      "outcome": "Placed at MNC"
    }
  ],
  "missing_skills": ["Cloud", "MongoDB"],
  "recommended_path": "Based on your profile..."
}
```

---

## 🎨 Design

| Token            | Value       |
|------------------|-------------|
| Background       | `#0f172a`   |
| Card Surface     | `#1e293b`   |
| Accent Blue      | `#3b82f6`   |
| Accent Indigo    | `#6366f1`   |
| Success Green    | `#22c55e`   |
| Warning Amber    | `#f59e0b`   |
| Danger Red       | `#ef4444`   |

---

## 🏫 Academic Information

| Field       | Value |
|-------------|-------|
| University  | Aditya University |
| Department  | Computer Science & Engineering |
| Programme   | B.Tech — Final Year Project |
| Year        | 2025–2026 |
| GitHub      | [ramalokeshreddyp/career-metric](https://github.com/ramalokeshreddyp/career-metric) |
