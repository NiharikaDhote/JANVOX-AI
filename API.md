# JANVOX AI — API Documentation

Base URL (local development): `http://127.0.0.1:8000`
Interactive OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs`

---

## 1. Health & Metadata

### `GET /api/health`
Returns service status and genuine 4-fold cross-validation metadata from the trained TF-IDF + Logistic Regression model.

### `GET /api/meta`
Returns supported categories, languages (`English`, `Hindi`), statuses, priority levels, civic zones with center coordinates, and seeded municipal departments.

---

## 2. Authentication (Admin)

### `POST /api/auth/login`
Authenticates an administrator and issues a JWT Bearer token.
- **Request JSON:** `{ "username": "admin", "password": "sheinnovates2026" }`
- **Response JSON:** `{ "access_token": "...", "token_type": "bearer", "username": "admin", "expires_in_hours": 12 }`

---

## 3. Complaints & Citizen Tracking

### `POST /api/complaints`
Submits a new citizen grievance (`multipart/form-data`).
- **Form Fields:**
  - `citizen_name` (required, 2–120 chars)
  - `description` (required, 10–2000 chars)
  - `category` (required, one of the 7 supported categories)
  - `location` (required, 3–200 chars)
  - `ward_zone` (optional, defaults to `Central Zone`)
  - `language` (`English` or `Hindi`)
  - `latitude`, `longitude` (optional floats)
  - `image` (optional `.jpg`, `.jpeg`, `.png`, `.webp`, max 5 MB, magic-byte verified)
- **Response (`201 Created`):** Generated `tracking_id` (`JVX-YYYY-XXXX`) and stored complaint + AI analysis summary.

### `GET /api/complaints`
Lists stored complaints with optional query filters: `category`, `status`, `priority`, `ward_zone`, `date_from`, `date_to`, `search`.
- Without an admin Bearer token, `citizen_name` is masked for privacy.

### `GET /api/complaints/{id}`
Fetches a single complaint by numeric primary key along with its status history and AI analysis record.

### `GET /api/complaints/track/{tracking_id}`
Public citizen tracking lookup by unique tracking ID (e.g. `JVX-DEMO-1001`). Returns complaint summary, department, current status, and chronological status update history.

### `PATCH /api/complaints/{id}/status` *(Admin Auth Required)*
Updates complaint status (`Pending`, `In Progress`, `Resolved`), optional verified category, assigned department, priority override, and remarks. Appends an entry to `complaint_status_history`.

---

## 4. Analytics & Hotspot Intelligence

### `GET /api/dashboard/stats`
Returns live aggregate counts from SQLite/PostgreSQL: total, pending, in-progress, resolved, high-priority, demo count, live count, and status/priority distributions.

### `GET /api/analytics/categories`
Returns category-wise complaint counts and resolution counts from stored records.

### `GET /api/analytics/hotspots`
Groups stored complaints by civic zone, computes active vs. resolved counts, identifies recurring categories, recommends areas for administrative field inspection, and returns map markers.

---

## 5. AI Decision-Support Endpoint

### `POST /api/ai/analyze`
Runs NLP preprocessing, TF-IDF + Logistic Regression classification, keyword extraction, TF-IDF cosine similarity duplicate detection, and 5-factor explainable priority scoring on provided text without modifying the database.
