"""SQLAlchemy ORM models for JANVOX AI.

Tables:
- citizens
- departments
- complaints
- complaint_status_history
- ai_analysis_results
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship
from database.connection import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Citizen(Base):
    """Stores basic citizen submitter metadata.

    Personal details are kept private and never exposed in public endpoints.
    """

    __tablename__ = "citizens"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    preferred_language = Column(String(20), nullable=False, default="English")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    complaints = relationship("Complaint", back_populates="citizen")


class Department(Base):
    """Municipal departments responsible for resolving civic grievances."""

    __tablename__ = "departments"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(40), unique=True, nullable=False, index=True)
    name = Column(String(150), unique=True, nullable=False)
    description = Column(Text, nullable=True)
    sla_hours = Column(Integer, nullable=False, default=48)

    complaints = relationship("Complaint", back_populates="department")


class Complaint(Base):
    """Core civic grievance table linking citizen, department, status, and AI results."""

    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True, index=True)
    tracking_id = Column(String(32), unique=True, nullable=False, index=True)
    citizen_id = Column(Integer, ForeignKey("citizens.id"), nullable=False)
    department_id = Column(Integer, ForeignKey("departments.id"), nullable=True)

    description = Column(Text, nullable=False)
    citizen_category = Column(String(100), nullable=False)
    ai_predicted_category = Column(String(100), nullable=True)
    final_category = Column(String(100), nullable=False, index=True)

    location_name = Column(String(200), nullable=False, index=True)
    ward_zone = Column(String(100), nullable=False, default="Central Zone")
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)

    language = Column(String(20), nullable=False, default="English")
    image_path = Column(String(300), nullable=True)

    status = Column(String(30), nullable=False, default="Pending", index=True)
    priority_level = Column(String(20), nullable=False, default="Medium", index=True)
    priority_score = Column(Float, nullable=False, default=50.0)

    # Clearly marks synthetic/sample data vs. live citizen submissions
    is_demo = Column(Boolean, nullable=False, default=False)

    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    citizen = relationship("Citizen", back_populates="complaints")
    department = relationship("Department", back_populates="complaints")
    status_history = relationship(
        "ComplaintStatusHistory",
        back_populates="complaint",
        cascade="all, delete-orphan",
        order_by="ComplaintStatusHistory.created_at.asc()",
    )
    ai_analysis = relationship(
        "AIAnalysisResult",
        back_populates="complaint",
        uselist=False,
        cascade="all, delete-orphan",
    )


class ComplaintStatusHistory(Base):
    """Audit trail of status changes and administrative remarks for a complaint."""

    __tablename__ = "complaint_status_history"

    id = Column(Integer, primary_key=True, index=True)
    complaint_id = Column(Integer, ForeignKey("complaints.id"), nullable=False, index=True)
    status = Column(String(30), nullable=False)
    remarks = Column(Text, nullable=True)
    updated_by = Column(String(100), nullable=False, default="System")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    complaint = relationship("Complaint", back_populates="status_history")


class AIAnalysisResult(Base):
    """Stores transparent AI/ML decision-support outputs for each complaint.

    All outputs are explicitly labeled as decision-support predictions,
    never as verified facts or automated rejections.
    """

    __tablename__ = "ai_analysis_results"

    id = Column(Integer, primary_key=True, index=True)
    complaint_id = Column(Integer, ForeignKey("complaints.id"), unique=True, nullable=False)

    cleaned_text = Column(Text, nullable=False)
    predicted_category = Column(String(100), nullable=False)
    confidence_score = Column(Float, nullable=False)
    extracted_keywords_json = Column(Text, nullable=False, default="[]")
    suggested_department = Column(String(150), nullable=False)

    priority_score = Column(Float, nullable=False)
    priority_level = Column(String(20), nullable=False)
    priority_factors_json = Column(Text, nullable=False, default="{}")

    similar_complaints_json = Column(Text, nullable=False, default="[]")
    similarity_threshold_used = Column(Float, nullable=False, default=0.45)

    model_version = Column(String(60), nullable=False, default="tfidf-logreg-v1")
    disclaimer = Column(
        Text,
        nullable=False,
        default=(
            "AI predictions are advisory decision-support signals based on text patterns "
            "and rule-based heuristics. Final verification and assignment remain with human administrators."
        ),
    )
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    complaint = relationship("Complaint", back_populates="ai_analysis")
