"""Database initialization and demo data seeder for JANVOX AI.

Trains the baseline TF-IDF + Logistic Regression model if needed,
creates all tables, seeds municipal departments, and populates the
clearly-marked demo complaints with genuine AI analysis records.
"""

import json
from datetime import datetime, timedelta, timezone
from sqlalchemy.orm import Session

from ai_ml.classifier import predict_category, train_and_save_model
from ai_ml.duplicate_detector import find_similar_complaints
from ai_ml.preprocess import clean_text, extract_keywords
from ai_ml.priority_scorer import compute_explainable_priority
from database.connection import Base, SessionLocal, engine
from database.models import (
    AIAnalysisResult,
    Citizen,
    Complaint,
    ComplaintStatusHistory,
    Department,
)
from datasets.civic_training_data import CATEGORY_TO_DEPARTMENT
from datasets.demo_complaints import get_demo_complaints, get_demo_departments


def seed_database(db: Session) -> dict:
    """Create tables and seed departments + demo complaints if empty."""
    Base.metadata.create_all(bind=engine)
    model_meta = train_and_save_model(force_retrain=False)

    # 1. Seed departments idempotently
    dept_map = {}
    for dept_data in get_demo_departments():
        existing = db.query(Department).filter(Department.code == dept_data["code"]).first()
        if not existing:
            existing = Department(**dept_data)
            db.add(existing)
            db.flush()
        dept_map[existing.code] = existing

    # 2. Seed demo complaints only if no complaints exist yet
    existing_count = db.query(Complaint).count()
    if existing_count > 0:
        db.commit()
        return {
            "seeded": False,
            "existing_complaints": existing_count,
            "model_metadata": model_meta,
        }

    now = datetime.now(timezone.utc)
    inserted_records = []

    for item in get_demo_complaints():
        created_at = now - timedelta(hours=item["hours_ago"])

        citizen = Citizen(
            name=item["citizen_name"],
            preferred_language=item["language"],
            created_at=created_at,
        )
        db.add(citizen)
        db.flush()

        # Run real AI preprocessing & classification on demo text
        cleaned = clean_text(item["description"])
        keywords = extract_keywords(item["description"], top_k=6)
        pred = predict_category(item["description"])
        dept_code, dept_name = CATEGORY_TO_DEPARTMENT.get(
            item["citizen_category"],
            (pred["suggested_department_code"], pred["suggested_department"]),
        )
        dept_obj = dept_map.get(dept_code)

        # Duplicate check against previously seeded complaints in this loop
        similar = find_similar_complaints(
            target_description=item["description"],
            target_location=item["location_name"],
            target_ward=item["ward_zone"],
            target_lat=item["latitude"],
            target_lon=item["longitude"],
            existing_records=inserted_records,
            threshold=0.35,
        )

        nearby_same_zone = sum(
            1
            for rec in inserted_records
            if rec["ward_zone"] == item["ward_zone"] and rec["status"] != "Resolved"
        )

        priority_info = compute_explainable_priority(
            description=item["description"],
            category=item["citizen_category"],
            location_name=item["location_name"],
            hours_unresolved=float(item["hours_ago"]),
            nearby_similar_count=nearby_same_zone,
            status=item["status"],
        )

        complaint = Complaint(
            tracking_id=item["tracking_id"],
            citizen_id=citizen.id,
            department_id=dept_obj.id if dept_obj else None,
            description=item["description"],
            citizen_category=item["citizen_category"],
            ai_predicted_category=pred["predicted_category"],
            final_category=item["citizen_category"],
            location_name=item["location_name"],
            ward_zone=item["ward_zone"],
            latitude=item["latitude"],
            longitude=item["longitude"],
            language=item["language"],
            status=item["status"],
            priority_level=priority_info["priority_level"],
            priority_score=priority_info["priority_score"],
            is_demo=True,
            created_at=created_at,
            updated_at=created_at,
        )
        db.add(complaint)
        db.flush()

        # Status history timeline
        db.add(
            ComplaintStatusHistory(
                complaint_id=complaint.id,
                status="Pending",
                remarks="Demo complaint registered in JANVOX AI portal.",
                updated_by="System (Demo Seed)",
                created_at=created_at,
            )
        )
        if item["status"] in ("In Progress", "Resolved"):
            db.add(
                ComplaintStatusHistory(
                    complaint_id=complaint.id,
                    status="In Progress",
                    remarks=f"Assigned to {dept_name} for field verification (Demo).",
                    updated_by="Admin Reviewer (Demo)",
                    created_at=created_at + timedelta(hours=6),
                )
            )
        if item["status"] == "Resolved":
            db.add(
                ComplaintStatusHistory(
                    complaint_id=complaint.id,
                    status="Resolved",
                    remarks="Field team resolved the reported issue and closed ticket (Demo).",
                    updated_by="Department Engineer (Demo)",
                    created_at=created_at + timedelta(hours=24),
                )
            )

        # AI Analysis Result row
        db.add(
            AIAnalysisResult(
                complaint_id=complaint.id,
                cleaned_text=cleaned,
                predicted_category=pred["predicted_category"],
                confidence_score=pred["confidence_score"],
                extracted_keywords_json=json.dumps(keywords, ensure_ascii=False),
                suggested_department=pred["suggested_department"],
                priority_score=priority_info["priority_score"],
                priority_level=priority_info["priority_level"],
                priority_factors_json=json.dumps(priority_info["factors"], ensure_ascii=False),
                similar_complaints_json=json.dumps(similar, ensure_ascii=False),
                similarity_threshold_used=0.35,
                model_version=pred["model_version"],
            )
        )

        inserted_records.append(
            {
                "id": complaint.id,
                "tracking_id": complaint.tracking_id,
                "description": complaint.description,
                "location_name": complaint.location_name,
                "ward_zone": complaint.ward_zone,
                "latitude": complaint.latitude,
                "longitude": complaint.longitude,
                "status": complaint.status,
                "is_demo": True,
            }
        )

    db.commit()
    return {
        "seeded": True,
        "inserted_complaints": len(inserted_records),
        "model_metadata": model_meta,
    }


if __name__ == "__main__":
    session = SessionLocal()
    try:
        result = seed_database(session)
        print("JANVOX AI seed result:", json.dumps(result, indent=2))
    finally:
        session.close()
