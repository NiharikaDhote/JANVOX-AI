"""Explainable Priority Scoring Engine for JANVOX AI.

Calculates a transparent 0-100 decision-support score from five verifiable
civic factors instead of opaque black-box models or sentiment alone:
1. Safety Impact (0-30)
2. Complaint Category Weight (0-20)
3. Duration Unresolved (0-20)
4. Nearby Similar Complaints (0-15)
5. Location Context (0-15)

All scores are explicitly labeled as advisory decision-support estimates,
not official government priority classifications.
"""

from typing import Any, Dict, List


CATEGORY_BASE_WEIGHTS = {
    "Drainage & Sewage": 18,
    "Water Leakage": 17,
    "Water Supply Issues": 16,
    "Potholes & Damaged Roads": 16,
    "Broken Streetlights": 15,
    "Public Sanitation": 14,
    "Garbage Accumulation": 12,
}

SAFETY_KEYWORDS = {
    "open manhole": 28,
    "manhole": 24,
    "accident": 26,
    "skidding": 24,
    "hanging wire": 28,
    "electric": 24,
    "contaminated": 25,
    "muddy": 20,
    "burst": 22,
    "flooding": 24,
    "sewage": 22,
    "pitch dark": 22,
    "safety risk": 20,
    "danger": 24,
    "deep pothole": 24,
    "pothole": 18,
    "दुर्घटना": 26,
    "मैनहोल": 26,
    "खतरा": 24,
    "गंदा": 18,
}

SENSITIVE_LOCATION_TERMS = {
    "school": 15,
    "hospital": 15,
    "clinic": 14,
    "hostel": 14,
    "college": 13,
    "bus stand": 12,
    "bus stop": 12,
    "railway": 12,
    "market": 11,
    "mandi": 11,
    "square": 10,
    "chowk": 10,
    "crossing": 10,
    "junction": 10,
    "park": 9,
    "स्कूल": 15,
    "अस्पताल": 15,
    "चौराहे": 10,
}


def compute_explainable_priority(
    description: str,
    category: str,
    location_name: str,
    hours_unresolved: float = 0.0,
    nearby_similar_count: int = 0,
    status: str = "Pending",
) -> Dict[str, Any]:
    """Compute a transparent priority score (0-100) and factor-by-factor explanation."""
    text_lower = f"{description} {location_name}".lower()

    # 1. Safety Impact (0-30)
    matched_safety: List[str] = []
    safety_score = 8  # baseline civic disruption
    for term, weight in SAFETY_KEYWORDS.items():
        if term in text_lower:
            matched_safety.append(term)
            safety_score = max(safety_score, weight)
    if len(matched_safety) >= 2:
        safety_score = min(30, safety_score + 4)
    safety_reason = (
        f"Detected hazard indicators: {', '.join(matched_safety[:4])}"
        if matched_safety
        else "Standard civic issue without explicit physical hazard terms"
    )

    # 2. Complaint Category Weight (0-20)
    category_score = CATEGORY_BASE_WEIGHTS.get(category, 12)
    category_reason = f"Base civic urgency weight for '{category}'"

    # 3. Duration Unresolved (0-20)
    if status == "Resolved":
        duration_score = 0
        duration_reason = "Complaint is marked Resolved (0 urgency points)"
    elif hours_unresolved >= 72:
        duration_score = 20
        duration_reason = f"Unresolved for {int(hours_unresolved)}h (>72h threshold)"
    elif hours_unresolved >= 48:
        duration_score = 16
        duration_reason = f"Unresolved for {int(hours_unresolved)}h (48-72h window)"
    elif hours_unresolved >= 24:
        duration_score = 11
        duration_reason = f"Unresolved for {int(hours_unresolved)}h (24-48h window)"
    elif hours_unresolved >= 6:
        duration_score = 6
        duration_reason = f"Recently reported ({int(hours_unresolved)}h ago)"
    else:
        duration_score = 4
        duration_reason = "Newly submitted complaint (<6h)"

    # 4. Nearby Similar Complaints (0-15)
    if nearby_similar_count >= 3:
        cluster_score = 15
    elif nearby_similar_count == 2:
        cluster_score = 11
    elif nearby_similar_count == 1:
        cluster_score = 7
    else:
        cluster_score = 2
    cluster_reason = (
        f"{nearby_similar_count} related/nearby complaint(s) in the same area"
        if nearby_similar_count > 0
        else "No active nearby cluster detected yet"
    )

    # 5. Location Context (0-15)
    matched_locations: List[str] = []
    location_score = 5
    for term, weight in SENSITIVE_LOCATION_TERMS.items():
        if term in text_lower:
            matched_locations.append(term)
            location_score = max(location_score, weight)
    location_reason = (
        f"Sensitive or high-footfall vicinity ({', '.join(matched_locations[:3])})"
        if matched_locations
        else "General residential/street context"
    )

    total_score = float(
        min(100, safety_score + category_score + duration_score + cluster_score + location_score)
    )

    if total_score >= 65:
        priority_level = "High"
    elif total_score >= 42:
        priority_level = "Medium"
    else:
        priority_level = "Low"

    return {
        "priority_score": round(total_score, 1),
        "priority_level": priority_level,
        "factors": [
            {
                "factor": "Safety Impact",
                "score": safety_score,
                "max_score": 30,
                "reason": safety_reason,
            },
            {
                "factor": "Complaint Category",
                "score": category_score,
                "max_score": 20,
                "reason": category_reason,
            },
            {
                "factor": "Duration Unresolved",
                "score": duration_score,
                "max_score": 20,
                "reason": duration_reason,
            },
            {
                "factor": "Nearby Similar Complaints",
                "score": cluster_score,
                "max_score": 15,
                "reason": cluster_reason,
            },
            {
                "factor": "Location Context",
                "score": location_score,
                "max_score": 15,
                "reason": location_reason,
            },
        ],
        "disclaimer": (
            "Advisory decision-support score only — not an official government priority. "
            "Human administrators review and confirm all escalations."
        ),
    }
