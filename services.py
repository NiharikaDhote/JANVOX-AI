"""Business logic and serialization services for JANVOX AI backend."""

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session, joinedload

from ai_ml.classifier import predict_category
from ai_ml.duplicate_detector import find_similar_complaints
from ai_ml.preprocess import clean_text, extract_keywords
from ai_ml.priority_scorer import compute_explainable_priority
from backend.config import settings
from database.models import (
    AIAnalysisResult,
    Citizen,
    Complaint,
    ComplaintStatusHistory,
    Department,
)
from datasets.civic_training_data import CATEGORIES, CATEGORY_TO_DEPARTMENT

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

ZONE_COORDINATES = {
    "Bhawarkuan Zone": (22.6926, 75.8673),
    "Rajwada Zone": (22.7186, 75.8557),
    "Vijay Nagar Zone": (22.7532, 75.8937),
    "Palasia Zone": (22.7244, 75.8839),
    "Geeta Bhawan Zone": (22.7160, 75.8810),
    "Sapna Sangeeta Zone": (22.7042, 75.8695),
    "Central Zone": (22.7196, 75.8577),
}


def mask_citizen_name(name: str, is_demo: bool, is_admin: bool) -> str:
    """Protect citizen privacy on public endpoints while allowing admin review."""
    if is_admin:
        return name
    if is_demo:
        return "Demo Citizen (Redacted)"
    return "Citizen (Protected)"


def _is_valid_image_bytes(header: bytes, ext: str) -> bool:
    """Verify magic bytes match the claimed image extension."""
    if ext in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if ext == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if ext == ".webp":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    return False


async def save_validated_upload(file: Optional[UploadFile]) -> Optional[str]:
    """Validate uploaded image extension, magic header, and size limit."""
    if file is None or not file.filename:
        return None

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image format '{ext}'. Allowed: .jpg, .jpeg, .png, .webp",
        )

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded image exceeds maximum size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )

    if len(content) < 12 or not _is_valid_image_bytes(content[:16], ext):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file content does not match a valid JPEG, PNG, or WEBP image.",
        )

    safe_filename = f"jvx_{secrets.token_hex(10)}{ext}"
    dest = settings.UPLOAD_DIR / safe_filename
    dest.write_bytes(content)
    return f"/uploads/{safe_filename}"


def generate_tracking_id(db: Session) -> str:
    """Generate a unique human-readable tracking ID (e.g., JVX-2026-4819)."""
    year = datetime.now(timezone.utc).year
    for _ in range(15):
        suffix = f"{secrets.randbelow(9000) + 1000}"
        candidate = f"JVX-{year}-{suffix}"
        exists = db.query(Complaint.id).filter(Complaint.tracking_id == candidate).first()
        if not exists:
            return candidate
    return f"JVX-{year}-{secrets.token_hex(3).upper()}"


def serialize_complaint(
    complaint: Complaint,
    is_admin: bool = False,
    include_history: bool = True,
    include_ai: bool = True,
) -> Dict[str, Any]:
    """Convert a Complaint ORM instance into a safe JSON-serializable dict."""
    ai_block = None
    if include_ai and complaint.ai_analysis:
        ai = complaint.ai_analysis
        ai_block = {
            "cleaned_text": ai.cleaned_text,
            "predicted_category": ai.predicted_category,
            "confidence_score": ai.confidence_score,
            "extracted_keywords": json.loads(ai.extracted_keywords_json or "[]"),
            "suggested_department": ai.suggested_department,
            "priority_score": ai.priority_score,
            "priority_level": ai.priority_level,
            "priority_factors": json.loads(ai.priority_factors_json or "[]"),
            "similar_complaints": json.loads(ai.similar_complaints_json or "[]"),
            "similarity_threshold_used": ai.similarity_threshold_used,
            "model_version": ai.model_version,
            "disclaimer": ai.disclaimer,
        }

    history_block = []
    if include_history:
        history_block = [
            {
                "id": item.id,
                "status": item.status,
                "remarks": item.remarks,
                "updated_by": item.updated_by,
                "created_at": item.created_at.isoformat(),
            }
            for item in complaint.status_history
        ]

    return {
        "id": complaint.id,
        "tracking_id": complaint.tracking_id,
        "citizen_name": mask_citizen_name(
            complaint.citizen.name if complaint.citizen else "Citizen",
            complaint.is_demo,
            is_admin,
        ),
        "description": complaint.description,
        "citizen_category": complaint.citizen_category,
        "ai_predicted_category": complaint.ai_predicted_category,
        "final_category": complaint.final_category,
        "location_name": complaint.location_name,
        "ward_zone": complaint.ward_zone,
        "latitude": complaint.latitude,
        "longitude": complaint.longitude,
        "language": complaint.language,
        "image_url": complaint.image_path,
        "status": complaint.status,
        "priority_level": complaint.priority_level,
        "priority_score": complaint.priority_score,
        "department_code": complaint.department.code if complaint.department else None,
        "department_name": complaint.department.name if complaint.department else "Unassigned",
        "is_demo": complaint.is_demo,
        "created_at": complaint.created_at.isoformat(),
        "updated_at": complaint.updated_at.isoformat(),
        "status_history": history_block,
        "ai_analysis": ai_block,
    }


def _existing_complaint_dicts(db: Session) -> List[Dict[str, Any]]:
    """Fetch minimal complaint dictionaries for duplicate similarity checks."""
    rows = db.query(Complaint).all()
    return [
        {
            "id": row.id,
            "tracking_id": row.tracking_id,
            "description": row.description,
            "location_name": row.location_name,
            "ward_zone": row.ward_zone,
            "latitude": row.latitude,
            "longitude": row.longitude,
            "status": row.status,
            "is_demo": row.is_demo,
        }
        for row in rows
    ]


def run_ai_pipeline_on_text(
    db: Session,
    description: str,
    location_name: str,
    ward_zone: str,
    latitude: Optional[float],
    longitude: Optional[float],
    chosen_category: Optional[str] = None,
    similarity_threshold: Optional[float] = None,
    exclude_complaint_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full AI analysis: preprocessing, ML classification, duplicates, priority."""
    threshold = similarity_threshold or settings.SIMILARITY_THRESHOLD
    cleaned = clean_text(description)
    keywords = extract_keywords(description, top_k=6)
    prediction = predict_category(description)

    existing_records = _existing_complaint_dicts(db)
    similar = find_similar_complaints(
        target_description=description,
        target_location=location_name,
        target_ward=ward_zone,
        target_lat=latitude,
        target_lon=longitude,
        existing_records=existing_records,
        threshold=threshold,
        exclude_complaint_id=exclude_complaint_id,
    )

    nearby_active = sum(
        1
        for rec in existing_records
        if rec["id"] != exclude_complaint_id
        and rec["ward_zone"].lower() == (ward_zone or "").lower()
        and rec["status"] != "Resolved"
    )

    effective_category = chosen_category or prediction["predicted_category"]
    priority = compute_explainable_priority(
        description=description,
        category=effective_category,
        location_name=location_name,
        hours_unresolved=0.0,
        nearby_similar_count=nearby_active,
        status="Pending",
    )

    return {
        "cleaned_text": cleaned,
        "prediction": prediction,
        "keywords": keywords,
        "similar_complaints": similar,
        "similarity_threshold_used": threshold,
        "priority": priority,
    }


def create_complaint_record(
    db: Session,
    citizen_name: str,
    description: str,
    citizen_category: str,
    location_name: str,
    ward_zone: str,
    language: str,
    latitude: Optional[float],
    longitude: Optional[float],
    image_path: Optional[str],
) -> Complaint:
    """Validate, analyze with AI, and persist a new citizen complaint."""
    if citizen_category not in CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid category '{citizen_category}'.",
        )

    if latitude is None or longitude is None:
        fallback_lat, fallback_lon = ZONE_COORDINATES.get(
            ward_zone, ZONE_COORDINATES["Central Zone"]
        )
        latitude = fallback_lat
        longitude = fallback_lon

    citizen = Citizen(name=citizen_name.strip(), preferred_language=language)
    db.add(citizen)
    db.flush()

    ai_output = run_ai_pipeline_on_text(
        db=db,
        description=description,
        location_name=location_name,
        ward_zone=ward_zone,
        latitude=latitude,
        longitude=longitude,
        chosen_category=citizen_category,
    )
    pred = ai_output["prediction"]
    priority = ai_output["priority"]

    # Map department from citizen-selected category initially; admin can override later
    dept_code, _ = CATEGORY_TO_DEPARTMENT.get(
        citizen_category,
        (pred["suggested_department_code"], pred["suggested_department"]),
    )
    dept = db.query(Department).filter(Department.code == dept_code).first()

    tracking_id = generate_tracking_id(db)
    complaint = Complaint(
        tracking_id=tracking_id,
        citizen_id=citizen.id,
        department_id=dept.id if dept else None,
        description=description.strip(),
        citizen_category=citizen_category,
        ai_predicted_category=pred["predicted_category"],
        final_category=citizen_category,
        location_name=location_name.strip(),
        ward_zone=ward_zone.strip() or "Central Zone",
        latitude=latitude,
        longitude=longitude,
        language=language,
        image_path=image_path,
        status="Pending",
        priority_level=priority["priority_level"],
        priority_score=priority["priority_score"],
        is_demo=False,
    )
    db.add(complaint)
    db.flush()

    db.add(
        ComplaintStatusHistory(
            complaint_id=complaint.id,
            status="Pending",
            remarks=(
                "Complaint submitted via JANVOX AI Citizen Portal. "
                f"Routed for review to {dept.name if dept else 'Municipal Review Queue'}."
            ),
            updated_by="Citizen Portal",
        )
    )

    db.add(
        AIAnalysisResult(
            complaint_id=complaint.id,
            cleaned_text=ai_output["cleaned_text"],
            predicted_category=pred["predicted_category"],
            confidence_score=pred["confidence_score"],
            extracted_keywords_json=json.dumps(ai_output["keywords"], ensure_ascii=False),
            suggested_department=pred["suggested_department"],
            priority_score=priority["priority_score"],
            priority_level=priority["priority_level"],
            priority_factors_json=json.dumps(priority["factors"], ensure_ascii=False),
            similar_complaints_json=json.dumps(
                ai_output["similar_complaints"], ensure_ascii=False
            ),
            similarity_threshold_used=ai_output["similarity_threshold_used"],
            model_version=pred["model_version"],
        )
    )

    db.commit()
    return (
        db.query(Complaint)
        .options(
            joinedload(Complaint.citizen),
            joinedload(Complaint.department),
            joinedload(Complaint.status_history),
            joinedload(Complaint.ai_analysis),
        )
        .filter(Complaint.id == complaint.id)
        .first()
    )
