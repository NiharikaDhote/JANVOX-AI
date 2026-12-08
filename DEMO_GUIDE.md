# JANVOX AI — Competition Demo & Architecture Guide

**Tagline:** Beyond Complaints. Towards Smarter Cities.  
**Team:** SheInnovates

---

## 1. Architecture Summary (Explainable to Judges)

1. **Frontend (`React + Vite + Tailwind CSS + Leaflet + OpenStreetMap`)**
   - Custom SVG Logo combining a **speech bubble**, **connected neural nodes**, and a **city skyline** in Midnight Navy (`#171B3B`), Royal Violet (`#7656E8`), Electric Cyan (`#26B9DC`), and Cloud White (`#F3F5FA`).
   - Six functional routes: Landing (`/`), Citizen Portal (`/submit`), Status Tracker (`/track`), Smart Admin Dashboard (`/dashboard`), Civic Hotspot Intelligence (`/hotspots`), and AI Analyzer (`/ai-analyzer`).

2. **Backend (`Python + FastAPI`) & Database (`SQLite`, PostgreSQL-ready)**
   - Normalized 5-table relational schema: `citizens`, `departments`, `complaints`, `complaint_status_history`, `ai_analysis_results`.
   - Switching from SQLite to PostgreSQL requires only changing `DATABASE_URL` in `.env`.
   - Security: Strict Pydantic validation, image magic-byte & 5 MB size checks, public privacy masking of citizen names, and JWT-protected administrative actions.

3. **Explainable AI/ML (`Scikit-learn + NLP`)**
   - **Preprocessing (`ai_ml/preprocess.py`)**: Normalizes English, Hinglish, and Hindi (Devanagari) text and extracts keywords.
   - **Category Classifier (`ai_ml/classifier.py`)**: `TF-IDF (word + character n-grams)` + `LogisticRegression(class_weight="balanced")`. Reports real 4-fold cross-validation metrics on the synthetic training set (`GET /api/health`).
   - **Duplicate Detection (`ai_ml/duplicate_detector.py`)**: Cosine similarity over TF-IDF vectors with a configurable threshold (`SIMILARITY_THRESHOLD=0.45`) and Haversine spatial comparison. Flags possible duplicates without ever auto-rejecting citizen reports.
   - **Explainable Priority Scoring (`ai_ml/priority_scorer.py`)**: 0–100 score built from 5 transparent factors (Safety Impact, Category Weight, Duration Unresolved, Nearby Similar Complaints, Location Context)—explicitly not sentiment-only.
   - **Civic Hotspot Intelligence (`ai_ml/hotspot_engine.py`)**: Aggregates stored records by zone and coordinates to surface recurring issue categories and recommend areas for field inspection, while clearly noting it does not predict future incidents.

---

## 2. Live 5-Minute Team Demonstration Script

1. **Start on Home (`/`)**: Show the custom logo, mission, and live SQLite counts.
2. **Submit a Real Complaint (`/submit`)**:
   - Enter a citizen name (e.g., `Kavya Rao`), select `Potholes & Damaged Roads`, `Bhawarkuan Zone`, and type: `"Deep pothole right outside Model School gate causing two-wheelers to skid."`
   - Click Submit → show the generated unique Tracking ID (e.g. `JVX-2026-XXXX`), masked public citizen name, and real-time AI analysis.
3. **Track Ticket (`/track`)**:
   - Paste the newly generated Tracking ID (or try `JVX-DEMO-1001`) to show chronological status history and department routing.
4. **Admin Dashboard (`/dashboard`)**:
   - Inspect the newly created complaint: show **Verified Facts** vs. **AI Model Predictions**, the **5-factor Priority breakdown**, and **Duplicate Detection** matching `JVX-DEMO-1001`!
   - Click **Admin Sign In** (`admin` / `sheinnovates2026`), update the ticket status to `In Progress` with inspection remarks, and show that it persists in the database and updates the citizen tracking timeline.
5. **Civic Hotspot Intelligence (`/hotspots`)**:
   - Show the Leaflet + OpenStreetMap view with `Bhawarkuan Zone` highlighted as a High Hotspot due to recurring road/drainage reports, and explain the methodology & Responsible AI notice.
6. **AI Analyzer (`/ai-analyzer`)**:
   - Test a Hindi complaint (`राजवाड़ा सब्जी मंडी के पास कचरे का ढेर लगा है`) and adjust the similarity threshold slider live.
