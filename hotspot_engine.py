"""Civic Hotspot Intelligence Engine for JANVOX AI.

Aggregates historical and active complaint records by civic zone and spatial
proximity to highlight recurring public problem areas for administrative
inspection. Explicitly explains its grouping methodology and does NOT claim
to predict future incidents with certainty.
"""

from collections import Counter, defaultdict
from typing import Any, Dict, List


def compute_civic_hotspots(complaints: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Group complaints by ward/zone to identify recurring civic issue hotspots.

    Each record in `complaints` is expected to contain:
    id, tracking_id, final_category, location_name, ward_zone,
    latitude, longitude, status, priority_score, priority_level, is_demo
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in complaints:
        zone = (item.get("ward_zone") or "Central Zone").strip()
        grouped[zone].append(item)

    hotspots: List[Dict[str, Any]] = []
    for zone, records in grouped.items():
        total_count = len(records)
        active_records = [r for r in records if r.get("status") != "Resolved"]
        active_count = len(active_records)
        resolved_count = total_count - active_count

        category_counts = Counter(r.get("final_category", "Unknown") for r in records)
        recurring_category, recurring_count = category_counts.most_common(1)[0]

        coords = [
            (r["latitude"], r["longitude"])
            for r in records
            if r.get("latitude") is not None and r.get("longitude") is not None
        ]
        if coords:
            avg_lat = sum(c[0] for c in coords) / len(coords)
            avg_lon = sum(c[1] for c in coords) / len(coords)
        else:
            avg_lat, avg_lon = 22.7196, 75.8577

        avg_priority = sum(float(r.get("priority_score", 50.0)) for r in records) / total_count
        high_priority_count = sum(1 for r in records if r.get("priority_level") == "High")
        demo_count = sum(1 for r in records if r.get("is_demo"))

        # Transparent threshold-based inspection recommendation
        if active_count >= 3 or (active_count >= 2 and avg_priority >= 65):
            severity = "Hotspot — Inspection Recommended"
            hotspot_level = "High"
            recommendation = (
                f"Recurring '{recurring_category}' reports ({recurring_count} of {total_count} records) "
                f"with {active_count} active unresolved issue(s). Recommend field inspection in {zone}."
            )
        elif active_count >= 2 or total_count >= 3:
            severity = "Emerging Cluster — Monitor"
            hotspot_level = "Moderate"
            recommendation = (
                f"Multiple complaints recorded in {zone} led by '{recurring_category}'. "
                "Schedule routine ward verification."
            )
        else:
            severity = "Localized — Standard Queue"
            hotspot_level = "Low"
            recommendation = f"Isolated complaint(s) in {zone}; handle via standard departmental SLA."

        hotspots.append(
            {
                "ward_zone": zone,
                "total_complaints": total_count,
                "active_complaints": active_count,
                "resolved_complaints": resolved_count,
                "high_priority_complaints": high_priority_count,
                "average_priority_score": round(avg_priority, 1),
                "recurring_category": recurring_category,
                "recurring_category_count": recurring_count,
                "category_breakdown": dict(category_counts),
                "hotspot_level": hotspot_level,
                "status_label": severity,
                "recommendation": recommendation,
                "center_lat": round(avg_lat, 5),
                "center_lon": round(avg_lon, 5),
                "sample_locations": list(dict.fromkeys(r.get("location_name", "") for r in records))[:4],
                "demo_records_count": demo_count,
            }
        )

    # Sort highest concentration & active burden first
    hotspots.sort(
        key=lambda h: (-h["active_complaints"], -h["total_complaints"], -h["average_priority_score"])
    )

    return {
        "hotspots": hotspots,
        "methodology": (
            "Hotspots are identified by grouping stored complaint records by municipal zone/ward "
            "and spatial coordinates, counting unresolved reports, detecting recurring issue categories, "
            "and averaging explainable priority scores. This highlights existing concentration patterns "
            "for administrative inspection—it is NOT a verified forecast of future incidents."
        ),
        "total_zones_analyzed": len(hotspots),
    }
