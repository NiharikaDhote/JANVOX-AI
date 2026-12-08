# JANVOX AI — Beyond Complaints. Towards Smarter Cities.

**Team:** SheInnovates  
**Project Type:** AI-Powered Smart Public Grievance Intelligence System (Student Innovation Project)

JANVOX AI helps citizens report public civic issues (potholes, garbage accumulation, water leakage, broken streetlights, drainage/sewage, water supply issues, and public sanitation) while equipping municipal reviewers with explainable AI triage, duplicate similarity detection, and spatial hotspot intelligence.

---

## Key Features & Responsible AI Design

1. **Citizen Complaint Portal (`/submit`)**: Bilingual (`English` / `Hindi`) intake form with validation, optional image upload (`.jpg`, `.png`, `.webp` up to 5 MB with magic-byte verification), interactive OpenStreetMap location picker, unique tracking ID generation (`JVX-YYYY-XXXX`), and real database persistence.
2. **Complaint Tracking (`/track`)**: Citizens look up any ticket ID to inspect current status, assigned department, and full chronological status history.
3. **Explainable AI Complaint Analysis (`/ai-analyzer` & Admin Inspector)**:
   - NLP text preprocessing preserving English, Hinglish, and Hindi (Devanagari).
   - Scikit-learn **TF-IDF (word + character n-grams) + Logistic Regression** category classifier.
   - Transparent **5-Factor Priority Score** (Safety Impact, Category Weight, Duration Unresolved, Nearby Similar Complaints, Location Context)—never sentiment alone.
   - **TF-IDF Cosine Similarity Duplicate Detection** with configurable threshold; flags potential matches for reviewers and never auto-rejects submissions.
   - Clear separation between model predictions and verified facts, keeping human administrators in final control.
4. **Smart Admin Dashboard (`/dashboard`)**: Live KPIs, category & status charts backed strictly by database records, multi-facet filters, JWT-protected admin actions, and citizen name masking on unauthenticated views.
5. **Civic Hotspot Intelligence (`/hotspots`)**: Clusters stored complaints by municipal zone and coordinates on an interactive Leaflet + OpenStreetMap view to surface recurring categories and inspection recommendations—clearly explaining methodology without claiming verified future incident forecasts.

---

## Project Structure

```text
JANVOX-AI/
├── ai_ml/                # NLP preprocessing, TF-IDF+LogReg classifier, duplicate & priority engines
├── backend/              # FastAPI app, JWT auth, config, schemas, upload security, REST APIs
├── database/             # SQLAlchemy models (SQLite default, PostgreSQL ready) & demo seeder
├── datasets/             # Synthetic training corpus & clearly labeled demo complaints
├── docs/                 # API documentation & demo walkthrough
├── frontend/             # React + Vite + Tailwind CSS + React Router + Leaflet UI
├── tests/                # Pytest end-to-end API & ML test suite
├── .env.example          # Environment configuration template (no paid API keys required)
├── requirements.txt      # Python dependencies
└── README.md
```

---

## Setup & Running Locally

### 1. Backend Setup (Python + FastAPI)

From the `JANVOX-AI` root directory:

```powershell
# Create & activate virtual environment (already created as .venv if using workspace)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Copy environment config (optional; defaults work out of the box)
copy .env.example .env

# Seed database & train baseline ML model (also runs automatically on server startup)
python -m database.seed

# Start FastAPI backend
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Backend API runs at `http://127.0.0.1:8000` (Swagger docs at `http://127.0.0.1:8000/docs`).

### 2. Frontend Setup (React + Vite + Tailwind + Leaflet)

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:5173` and proxies `/api` and `/uploads` to `http://127.0.0.1:8000`.

### 3. Demo Admin Credentials (Local Development)

- **Username:** `admin`
- **Password:** `sheinnovates2026`

*(Configured via `.env`; update `ADMIN_SECRET_KEY`, `ADMIN_USERNAME`, and `ADMIN_PASSWORD` before any real deployment.)*

### 4. Switching to PostgreSQL Later

Update `DATABASE_URL` in `.env` from SQLite to PostgreSQL (with `psycopg2-binary` installed):

```env
DATABASE_URL=postgresql+psycopg2://postgres:yourpassword@localhost:5432/janvox_ai
```

---

## Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
