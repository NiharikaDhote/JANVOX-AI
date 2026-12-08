"""Automated integration and unit tests for JANVOX AI backend & AI/ML modules."""

import os
import tempfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Use an isolated temporary SQLite database for tests so demo DB is untouched
_temp_dir = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_temp_dir.name).as_posix()}/test_janvox.db"
os.environ["UPLOAD_DIR"] = str(Path(_temp_dir.name) / "uploads")

from ai_ml.classifier import predict_category, train_and_save_model  # noqa: E402
from ai_ml.duplicate_detector import find_similar_complaints  # noqa: E402
from ai_ml.priority_scorer import compute_explainable_priority  # noqa: E402
from backend.main import app  # noqa: E402
from database.connection import Base, SessionLocal, engine  # noqa: E402
from database.seed import seed_database  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def setup_test_db():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
    finally:
        db.close()
    yield


client = TestClient(app)


def test_health_and_meta():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["project"] == "JANVOX AI"
    assert "cv_accuracy_mean" in body["model_metadata"]

    meta = client.get("/api/meta")
    assert meta.status_code == 200
    assert len(meta.json()["categories"]) == 7


def test_ai_classifier_english_and_hindi():
    train_and_save_model(force_retrain=False)
    en_pred = predict_category("Huge pothole on main road outside school gate")
    assert en_pred["predicted_category"] == "Potholes & Damaged Roads"
    assert 0.0 <= en_pred["confidence_score"] <= 1.0

    hi_pred = predict_category("गली में कचरे का ढेर लगा है और बदबू आ रही है")
    assert hi_pred["predicted_category"] == "Garbage Accumulation"


def test_explainable_priority_and_duplicates():
    prio = compute_explainable_priority(
        description="Open manhole outside school causing accident danger",
        category="Drainage & Sewage",
        location_name="Near School Gate",
        hours_unresolved=50,
        nearby_similar_count=2,
    )
    assert prio["priority_level"] == "High"
    assert len(prio["factors"]) == 5

    existing = [
        {
            "id": 1,
            "tracking_id": "JVX-DEMO-1001",
            "description": "Deep pothole outside Government Model School gate on Bhawarkuan Road",
            "location_name": "Model School Gate",
            "ward_zone": "Bhawarkuan Zone",
            "latitude": 22.6924,
            "longitude": 75.8672,
            "status": "Pending",
            "is_demo": True,
        }
    ]
    matches = find_similar_complaints(
        target_description="Deep pothole near Model School gate on Bhawarkuan Road",
        target_location="Model School Gate",
        target_ward="Bhawarkuan Zone",
        target_lat=22.6925,
        target_lon=75.8673,
        existing_records=existing,
        threshold=0.35,
    )
    assert len(matches) == 1
    assert matches[0]["tracking_id"] == "JVX-DEMO-1001"


def test_submit_track_and_privacy_masking():
    res = client.post(
        "/api/complaints",
        data={
            "citizen_name": "Riya Deshpande",
            "description": "Continuous water leakage from broken supply pipe near Palasia Square.",
            "category": "Water Leakage",
            "location": "Palasia Square Main Crossing",
            "ward_zone": "Palasia Zone",
            "language": "English",
        },
    )
    assert res.status_code == 201
    payload = res.json()
    tracking_id = payload["tracking_id"]
    assert tracking_id.startswith("JVX-")
    # Public response must mask private citizen name
    assert payload["complaint"]["citizen_name"] == "Citizen (Protected)"
    assert payload["complaint"]["is_demo"] is False

    # Public tracking lookup works
    track_res = client.get(f"/api/complaints/track/{tracking_id}")
    assert track_res.status_code == 200
    assert track_res.json()["tracking_id"] == tracking_id
    assert len(track_res.json()["status_history"]) == 1


def test_upload_validation_rejects_invalid_extension():
    res = client.post(
        "/api/complaints",
        data={
            "citizen_name": "Test User",
            "description": "Streetlight broken near residential lane causing dark stretch.",
            "category": "Broken Streetlights",
            "location": "Lane 4",
            "ward_zone": "Central Zone",
            "language": "English",
        },
        files={"image": ("script.txt", b"not an image", "text/plain")},
    )
    assert res.status_code == 400


def test_admin_auth_and_status_update():
    # Unauthenticated PATCH must be rejected
    complaints = client.get("/api/complaints").json()["complaints"]
    target_id = complaints[0]["id"]
    unauth = client.patch(
        f"/api/complaints/{target_id}/status",
        json={"status": "In Progress", "remarks": "Should fail"},
    )
    assert unauth.status_code == 401

    # Login with configured admin credentials
    login_res = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "sheinnovates2026"},
    )
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]

    # Authenticated PATCH succeeds
    patch_res = client.patch(
        f"/api/complaints/{target_id}/status",
        headers={"Authorization": f"Bearer {token}"},
        json={"status": "In Progress", "remarks": "Inspection team assigned."},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["status"] == "In Progress"


def test_dashboard_categories_hotspots_and_ai_endpoint():
    stats = client.get("/api/dashboard/stats")
    assert stats.status_code == 200
    assert stats.json()["total_complaints"] >= 16

    cats = client.get("/api/analytics/categories")
    assert cats.status_code == 200
    assert len(cats.json()["categories"]) == 7

    hotspots = client.get("/api/analytics/hotspots")
    assert hotspots.status_code == 200
    assert len(hotspots.json()["hotspots"]) >= 1
    assert "NOT a verified forecast" in hotspots.json()["methodology"]

    ai_res = client.post(
        "/api/ai/analyze",
        json={
            "description": "Overflowing garbage bin near Rajwada vegetable market causing foul smell.",
            "location_name": "Rajwada Market",
            "ward_zone": "Rajwada Zone",
            "similarity_threshold": 0.30,
        },
    )
    assert ai_res.status_code == 200
    assert ai_res.json()["predicted_category"] == "Garbage Accumulation"
