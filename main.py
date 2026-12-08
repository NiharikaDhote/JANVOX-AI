"""FastAPI REST API entrypoint for JANVOX AI.

Provides endpoints for citizen grievance submission, public ticket tracking,
admin authentication, smart dashboard analytics, hotspot intelligence, and
explainable AI complaint analysis.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from ai_ml.classifier import load_model_bundle
from ai_ml.hotspot_engine import compute_civic_hotspots
from backend.auth import (
    TOKEN_EXPIRE_HOURS,
    create_admin_token,
    get_optional_admin,
    require_admin,
    verify_admin_credentials,
)
from backend.config import settings
from backend.schemas import (
    AIAnalyzeRequest,
    AdminLoginRequest,
    AdminLoginResponse,
    StatusUpdateRequest,
)
from backend.services import (
    ZONE_COORDINATES,
    create_complaint_record,
    run_ai_pipeline_on_text,
    save_validated_upload,
    serialize_complaint,
)
from database.connection import SessionLocal, get_db
from database.models import Complaint, ComplaintStatusHistory, Department
from database.seed import seed_database
from datasets.civic_training_data import CATEGORIES


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure DB tables exist, ML model is trained, and demo records are seeded."""
    db = SessionLocal()
    try:
        seed_database(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="JANVOX AI API",
    description=(
        "AI-Powered Smart Public Grievance Intelligence System by Team SheInnovates. "
        "Beyond Complaints. Towards Smarter Cities."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve validated uploaded complaint photos
app.mount("/uploads", StaticFiles(directory=str(settings.UPLOAD_DIR)), name="uploads")


@app.get("/api/health")
def health_check():
    """Service health and AI model metadata endpoint."""
    bundle = load_model_bundle()
    return {
        "status": "ok",
        "project": "JANVOX AI",
        "team": "SheInnovates",
        "model_metadata": bundle.get("metadata", {}),
    }


@app.get("/api/meta")
def get_metadata(db: Session = Depends(get_db)):
    """Return supported categories, departments, and civic zones for forms and filters."""
    departments = db.query(Department).order_by(Department.name.asc()).all()
    return {
        "categories": CATEGORIES,
        "languages": ["English", "Hindi"],
        "statuses": ["Pending", "In Progress", "Resolved"],
        "priorities": ["High", "Medium", "Low"],
        "zones": [
            {"name": name, "latitude": coords[0], "longitude": coords[1]}
            for name, coords in ZONE_COORDINATES.items()
        ],
        "departments": [
            {
                "id": d.id,
                "code": d.code,
                "name": d.name,
                "description": d.description,
                "sla_hours": d.sla_hours,
            }
            for d in departments
        ],
        "similarity_threshold": settings.SIMILARITY_THRESHOLD,
    }


@app.post("/api/auth/login", response_model=AdminLoginResponse)
def admin_login(payload: AdminLoginRequest):
    """Authenticate municipal administrator and issue a JWT token."""
    if not verify_admin_credentials(payload.username, payload.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid administrator username or password.",
        )
    token = create_admin_token(payload.username)
    return AdminLoginResponse(
        access_token=token,
        username=payload.username,
        expires_in_hours=TOKEN_EXPIRE_HOURS,
    )


@app.post("/api/complaints", status_code=status.HTTP_201_CREATED)
async def submit_complaint(
    citizen_name: str = Form(..., min_length=2, max_length=120),
    description: str = Form(..., min_length=10, max_length=2000),
    category: str = Form(...),
    location: str = Form(..., min_length=3, max_length=200),
    ward_zone: str = Form(default="Central Zone", max_length=100),
    language: str = Form(default="English"),
    latitude: Optional[float] = Form(default=None),
    longitude: Optional[float] = Form(default=None),
    image: Optional[UploadFile] = File(default=None),
    db: Session = Depends(get_db),
):
    """Submit a new civic grievance with optional image upload and real-time AI analysis."""
    if language not in {"English", "Hindi"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Language must be 'English' or 'Hindi'.",
        )
    if latitude is not None and not (-90.0 <= latitude <= 90.0):
        raise HTTPException(status_code=400, detail="Latitude must be between -90 and 90.")
    if longitude is not None and not (-180.0 <= longitude <= 180.0):
        raise HTTPException(status_code=400, detail="Longitude must be between -180 and 180.")

    image_path = await save_validated_upload(image)

    complaint = create_complaint_record(
        db=db,
        citizen_name=citizen_name,
        description=description,
        citizen_category=category,
        location_name=location,
        ward_zone=ward_zone,
        language=language,
        latitude=latitude,
        longitude=longitude,
        image_path=image_path,
    )

    # Return serialized response (citizen name masked in public payload, tracking ID included)
    return {
        "message": "Complaint stored in database and analyzed successfully.",
        "tracking_id": complaint.tracking_id,
        "complaint": serialize_complaint(complaint, is_admin=False),
    }


@app.get("/api/complaints")
def list_complaints(
    category: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    priority: Optional[str] = Query(default=None),
    ward_zone: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    admin_user: Optional[str] = Depends(get_optional_admin),
):
    """List complaints with optional filters. Citizen names are masked unless admin-authenticated."""
    query = (
        db.query(Complaint)
        .options(
            joinedload(Complaint.citizen),
            joinedload(Complaint.department),
            joinedload(Complaint.status_history),
            joinedload(Complaint.ai_analysis),
        )
    )

    if category:
        query = query.filter(Complaint.final_category == category)
    if status_filter:
        query = query.filter(Complaint.status == status_filter)
    if priority:
        query = query.filter(Complaint.priority_level == priority)
    if ward_zone:
        query = query.filter(Complaint.ward_zone == ward_zone)
    if date_from:
        try:
            dt_from = datetime.fromisoformat(date_from).replace(tzinfo=timezone.utc)
            query = query.filter(Complaint.created_at >= dt_from)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date_from format (use YYYY-MM-DD).")
    if date_to:
        try:
            dt_to = datetime.fromisoformat(date_to).replace(
                hour=23, minute=59, second=59, tzinfo=timezone.utc
            )
            query = query.filter(Complaint.created_at <= dt_to)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date_to format (use YYYY-MM-DD).")
    if search:
        pattern = f"%{search.strip()}%"
        query = query.filter(
            (Complaint.description.ilike(pattern))
            | (Complaint.location_name.ilike(pattern))
            | (Complaint.tracking_id.ilike(pattern))
        )

    rows = query.order_by(Complaint.created_at.desc()).all()
    is_admin = admin_user is not None
    return {
        "count": len(rows),
        "is_admin_view": is_admin,
        "complaints": [serialize_complaint(row, is_admin=is_admin) for row in rows],
    }


@app.get("/api/complaints/track/{tracking_id}")
def track_complaint(tracking_id: str, db: Session = Depends(get_db)):
    """Public citizen tracking endpoint by unique tracking ID."""
    cleaned_id = tracking_id.strip().upper()
    complaint = (
        db.query(Complaint)
        .options(
            joinedload(Complaint.citizen),
            joinedload(Complaint.department),
            joinedload(Complaint.status_history),
            joinedload(Complaint.ai_analysis),
        )
        .filter(func.upper(Complaint.tracking_id) == cleaned_id)
        .first()
    )
    if not complaint:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No complaint found with tracking ID '{tracking_id}'.",
        )
    return serialize_complaint(complaint, is_admin=False)


@app.get("/api/complaints/{complaint_id}")
def get_complaint(
    complaint_id: int,
    db: Session = Depends(get_db),
    admin_user: Optional[str] = Depends(get_optional_admin),
):
    """Fetch a single complaint and its AI analysis by numeric ID."""
    complaint = (
        db.query(Complaint)
        .options(
            joinedload(Complaint.citizen),
            joinedload(Complaint.department),
            joinedload(Complaint.status_history),
            joinedload(Complaint.ai_analysis),
        )
        .filter(Complaint.id == complaint_id)
        .first()
    )
    if not complaint:
        raise HTTPException(status_code=404, detail="Complaint not found.")
    return serialize_complaint(complaint, is_admin=admin_user is not None)


@app.patch("/api/complaints/{complaint_id}/status")
def update_complaint_status(
    complaint_id: int,
    payload: StatusUpdateRequest,
    db: Session = Depends(get_db),
    admin_user: str = Depends(require_admin),
):
    """Admin-only endpoint to update complaint status, department, or priority after human review."""
    complaint = (
        db.query(Complaint)
        .options(
            joinedload(Complaint.citizen),
            joinedload(Complaint.department),
            joinedload(Complaint.status_history),
            joinedload(Complaint.ai_analysis),
        )
        .filter(Complaint.id == complaint_id)
        .first()
    )
    if not complaint:
        raise HTTPException(status_code=404, detail="Complaint not found.")

    complaint.status = payload.status
    if payload.final_category:
        complaint.final_category = payload.final_category
    if payload.priority_level:
        complaint.priority_level = payload.priority_level
    if payload.department_code:
        dept = db.query(Department).filter(Department.code == payload.department_code).first()
        if not dept:
            raise HTTPException(status_code=400, detail="Invalid department_code.")
        complaint.department_id = dept.id

    complaint.updated_at = datetime.now(timezone.utc)

    remark_text = payload.remarks.strip() or f"Status updated to {payload.status} by administrator."
    db.add(
        ComplaintStatusHistory(
            complaint_id=complaint.id,
            status=payload.status,
            remarks=remark_text,
            updated_by=f"Admin ({admin_user})",
        )
    )
    db.commit()
    db.refresh(complaint)
    return serialize_complaint(complaint, is_admin=True)


@app.get("/api/dashboard/stats")
def get_dashboard_stats(db: Session = Depends(get_db)):
    """Return live aggregate statistics computed directly from stored database records."""
    complaints = db.query(Complaint).all()
    total = len(complaints)
    pending = sum(1 for c in complaints if c.status == "Pending")
    in_progress = sum(1 for c in complaints if c.status == "In Progress")
    resolved = sum(1 for c in complaints if c.status == "Resolved")
    high_priority = sum(1 for c in complaints if c.priority_level == "High")
    demo_count = sum(1 for c in complaints if c.is_demo)
    live_count = total - demo_count

    return {
        "total_complaints": total,
        "pending_complaints": pending,
        "in_progress_complaints": in_progress,
        "resolved_complaints": resolved,
        "high_priority_complaints": high_priority,
        "demo_records_count": demo_count,
        "live_records_count": live_count,
        "status_distribution": [
            {"status": "Pending", "count": pending},
            {"status": "In Progress", "count": in_progress},
            {"status": "Resolved", "count": resolved},
        ],
        "priority_distribution": [
            {"priority": "High", "count": high_priority},
            {
                "priority": "Medium",
                "count": sum(1 for c in complaints if c.priority_level == "Medium"),
            },
            {
                "priority": "Low",
                "count": sum(1 for c in complaints if c.priority_level == "Low"),
            },
        ],
    }


@app.get("/api/analytics/categories")
def get_category_analytics(db: Session = Depends(get_db)):
    """Return category-wise complaint counts and resolution breakdown from DB."""
    complaints = db.query(Complaint).all()
    stats = {
        cat: {
            "category": cat,
            "total": 0,
            "pending": 0,
            "in_progress": 0,
            "resolved": 0,
            "high_priority": 0,
        }
        for cat in CATEGORIES
    }

    for c in complaints:
        bucket = stats.setdefault(
            c.final_category,
            {
                "category": c.final_category,
                "total": 0,
                "pending": 0,
                "in_progress": 0,
                "resolved": 0,
                "high_priority": 0,
            },
        )
        bucket["total"] += 1
        if c.status == "Pending":
            bucket["pending"] += 1
        elif c.status == "In Progress":
            bucket["in_progress"] += 1
        elif c.status == "Resolved":
            bucket["resolved"] += 1
        if c.priority_level == "High":
            bucket["high_priority"] += 1

    ordered = sorted(stats.values(), key=lambda item: -item["total"])
    return {"categories": ordered, "total_records": len(complaints)}


@app.get("/api/analytics/hotspots")
def get_hotspot_analytics(db: Session = Depends(get_db)):
    """Compute civic hotspots and map markers from stored complaint records."""
    complaints = db.query(Complaint).all()
    records = [
        {
            "id": c.id,
            "tracking_id": c.tracking_id,
            "final_category": c.final_category,
            "location_name": c.location_name,
            "ward_zone": c.ward_zone,
            "latitude": c.latitude,
            "longitude": c.longitude,
            "status": c.status,
            "priority_score": c.priority_score,
            "priority_level": c.priority_level,
            "description": c.description[:140] + ("..." if len(c.description) > 140 else ""),
            "is_demo": c.is_demo,
        }
        for c in complaints
    ]
    hotspot_summary = compute_civic_hotspots(records)
    return {
        **hotspot_summary,
        "complaint_markers": records,
    }


@app.post("/api/ai/analyze")
def analyze_complaint_text(payload: AIAnalyzeRequest, db: Session = Depends(get_db)):
    """Run transparent AI analysis (classification, keywords, duplicates, priority) on text."""
    result = run_ai_pipeline_on_text(
        db=db,
        description=payload.description,
        location_name=payload.location_name,
        ward_zone=payload.ward_zone,
        latitude=payload.latitude,
        longitude=payload.longitude,
        similarity_threshold=payload.similarity_threshold,
    )
    pred = result["prediction"]
    priority = result["priority"]
    return {
        "cleaned_text": result["cleaned_text"],
        "predicted_category": pred["predicted_category"],
        "confidence_score": pred["confidence_score"],
        "top_predictions": pred["top_predictions"],
        "suggested_department": pred["suggested_department"],
        "extracted_keywords": result["keywords"],
        "similar_complaints": result["similar_complaints"],
        "similarity_threshold_used": result["similarity_threshold_used"],
        "priority_score": priority["priority_score"],
        "priority_level": priority["priority_level"],
        "priority_factors": priority["factors"],
        "model_version": pred["model_version"],
        "disclaimer": priority["disclaimer"],
    }
