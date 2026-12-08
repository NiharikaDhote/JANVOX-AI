"""Duplicate Complaint Detection using TF-IDF + Cosine Similarity.

Compares a new or target complaint against existing records in the database,
returns similarity scores and location comparisons, and respects a configurable
threshold. Never automatically rejects complaints.
"""

import math
from typing import Any, Dict, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ai_ml.preprocess import tokenize


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two GPS coordinates."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _compare_locations(
    loc_a: str,
    ward_a: Optional[str],
    lat_a: Optional[float],
    lon_a: Optional[float],
    loc_b: str,
    ward_b: Optional[str],
    lat_b: Optional[float],
    lon_b: Optional[float],
) -> str:
    """Create a human-readable comparison between two complaint locations."""
    parts: List[str] = []
    if ward_a and ward_b:
        if ward_a.strip().lower() == ward_b.strip().lower():
            parts.append(f"Same zone ({ward_b})")
        else:
            parts.append(f"Different zone ({ward_b})")

    if (
        lat_a is not None
        and lon_a is not None
        and lat_b is not None
        and lon_b is not None
    ):
        dist = haversine_km(lat_a, lon_a, lat_b, lon_b)
        parts.append(f"~{dist:.2f} km apart")
    else:
        tokens_a = set((loc_a or "").lower().split())
        tokens_b = set((loc_b or "").lower().split())
        overlap = tokens_a & tokens_b
        if overlap:
            parts.append("Matching location keywords")
        else:
            parts.append("Different street/landmark text")

    return " · ".join(parts) if parts else "Location comparison unavailable"


def find_similar_complaints(
    target_description: str,
    target_location: str,
    target_ward: Optional[str],
    target_lat: Optional[float],
    target_lon: Optional[float],
    existing_records: List[Dict[str, Any]],
    threshold: float = 0.45,
    exclude_complaint_id: Optional[int] = None,
    max_results: int = 5,
) -> List[Dict[str, Any]]:
    """Find existing complaints whose text similarity exceeds `threshold`.

    `existing_records` should be dicts with keys:
    id, tracking_id, description, location_name, ward_zone, latitude, longitude, status, is_demo
    """
    candidates = [
        rec for rec in existing_records if rec.get("id") != exclude_complaint_id
    ]
    if not candidates or not target_description.strip():
        return []

    target_tokens = " ".join(tokenize(target_description, include_bilingual_bridge=True))
    corpus = [target_tokens] + [
        " ".join(tokenize(rec.get("description", ""), include_bilingual_bridge=True))
        for rec in candidates
    ]

    if not any(corpus):
        return []

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    matches: List[Dict[str, Any]] = []
    for rec, sim in zip(candidates, similarities):
        score = float(sim)
        if score >= threshold:
            desc = rec.get("description", "")
            excerpt = desc[:160] + ("..." if len(desc) > 160 else "")
            matches.append(
                {
                    "complaint_id": rec["id"],
                    "tracking_id": rec["tracking_id"],
                    "description_excerpt": excerpt,
                    "similarity_score": round(score, 4),
                    "location_name": rec.get("location_name", ""),
                    "ward_zone": rec.get("ward_zone", ""),
                    "location_comparison": _compare_locations(
                        target_location,
                        target_ward,
                        target_lat,
                        target_lon,
                        rec.get("location_name", ""),
                        rec.get("ward_zone"),
                        rec.get("latitude"),
                        rec.get("longitude"),
                    ),
                    "status": rec.get("status", "Pending"),
                    "is_demo": bool(rec.get("is_demo", False)),
                }
            )

    matches.sort(key=lambda item: -item["similarity_score"])
    return matches[:max_results]
