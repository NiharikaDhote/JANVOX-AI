"""Pydantic schemas for JANVOX AI REST API input validation and responses."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator

from datasets.civic_training_data import CATEGORIES

ALLOWED_LANGUAGES = {"English", "Hindi"}
ALLOWED_STATUSES = {"Pending", "In Progress", "Resolved"}
ALLOWED_PRIORITIES = {"High", "Medium", "Low"}


class AdminLoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=60)
    password: str = Field(..., min_length=1, max_length=120)


class AdminLoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    expires_in_hours: int


class AIAnalyzeRequest(BaseModel):
    description: str = Field(..., min_length=10, max_length=2000)
    location_name: str = Field(default="", max_length=200)
    ward_zone: str = Field(default="Central Zone", max_length=100)
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.1, le=0.95)


class StatusUpdateRequest(BaseModel):
    status: str = Field(..., description="New status: Pending, In Progress, or Resolved")
    remarks: str = Field(default="", max_length=500)
    final_category: Optional[str] = Field(default=None)
    department_code: Optional[str] = Field(default=None)
    priority_level: Optional[str] = Field(default=None)

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        if value not in ALLOWED_STATUSES:
            raise ValueError(f"Status must be one of {sorted(ALLOWED_STATUSES)}")
        return value

    @field_validator("final_category")
    @classmethod
    def validate_category(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and value not in CATEGORIES:
            raise ValueError(f"Category must be one of {CATEGORIES}")
        return value

    @field_validator("priority_level")
    @classmethod
    def validate_priority(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and value not in ALLOWED_PRIORITIES:
            raise ValueError(f"Priority must be one of {sorted(ALLOWED_PRIORITIES)}")
        return value


class StatusHistoryItem(BaseModel):
    id: int
    status: str
    remarks: Optional[str]
    updated_by: str
    created_at: str


class AIAnalysisSchema(BaseModel):
    cleaned_text: str
    predicted_category: str
    confidence_score: float
    extracted_keywords: List[str]
    suggested_department: str
    priority_score: float
    priority_level: str
    priority_factors: List[Dict[str, Any]]
    similar_complaints: List[Dict[str, Any]]
    similarity_threshold_used: float
    model_version: str
    disclaimer: str


class ComplaintResponse(BaseModel):
    id: int
    tracking_id: str
    citizen_name: str
    description: str
    citizen_category: str
    ai_predicted_category: Optional[str]
    final_category: str
    location_name: str
    ward_zone: str
    latitude: Optional[float]
    longitude: Optional[float]
    language: str
    image_url: Optional[str]
    status: str
    priority_level: str
    priority_score: float
    department_code: Optional[str]
    department_name: Optional[str]
    is_demo: bool
    created_at: str
    updated_at: str
    status_history: List[StatusHistoryItem] = []
    ai_analysis: Optional[AIAnalysisSchema] = None
