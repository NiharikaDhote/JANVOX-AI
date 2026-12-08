"""NLP Text Preprocessing & Keyword Extraction for JANVOX AI.

Supports English, Hindi (Devanagari), and common transliterated Hinglish terms
used in Indian civic grievance reporting.
"""

import re
import unicodedata
from collections import Counter
from typing import List

# Stopwords for English and common Hindi/Hinglish functional words
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "our",
    "that", "the", "their", "there", "these", "this", "to", "was", "were",
    "will", "with", "very", "past", "since", "near", "days", "day", "weeks",
    "hai", "hain", "ka", "ke", "ki", "ko", "mein", "par", "se", "aur", "nahi",
    "bahut", "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "ho", "kar",
    "हैं", "है", "का", "के", "की", "को", "में", "पर", "से", "और", "नहीं",
    "बहुत", "रहा", "रही", "रहे", "गया", "गयी", "हो", "कर", "पास", "से",
}

# Small bilingual domain bridge so Devanagari keywords also contribute
# intelligible English tokens to keyword display and similarity matching.
HINDI_TERM_MAP = {
    "सड़क": "road",
    "गड्ढा": "pothole",
    "गड्ढों": "potholes",
    "कचरा": "garbage",
    "कचरे": "garbage",
    "कूड़ादान": "dustbin",
    "बदबू": "foul_smell",
    "पानी": "water",
    "पाइपलाइन": "pipeline",
    "पाइप": "pipe",
    "रिसाव": "leakage",
    "स्ट्रीट": "street",
    "लाइट": "light",
    "बत्ती": "light",
    "अंधेरा": "dark",
    "नाली": "drain",
    "सीवर": "sewage",
    "गटर": "gutter",
    "मैनहोल": "manhole",
    "ओवरफ्लो": "overflow",
    "नल": "tap",
    "सप्लाई": "supply",
    "शौचालय": "toilet",
    "मच्छर": "mosquito",
    "गंदगी": "filth",
    "स्कूल": "school",
    "दुर्घटना": "accident",
}


def clean_text(text: str) -> str:
    """Normalize and clean complaint description while preserving Hindi and English words."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text).lower()
    # Remove URLs and email addresses
    normalized = re.sub(r"https?://\S+|www\.\S+", " ", normalized)
    normalized = re.sub(r"\S+@\S+", " ", normalized)
    # Keep alphanumeric, spaces, and Devanagari Unicode block (\u0900-\u097F)
    normalized = re.sub(r"[^\w\s\u0900-\u097F]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def tokenize(text: str, include_bilingual_bridge: bool = True) -> List[str]:
    """Tokenize cleaned text and strip stopwords."""
    cleaned = clean_text(text)
    tokens: List[str] = []
    for token in cleaned.split():
        if token in STOPWORDS or len(token) < 2:
            continue
        tokens.append(token)
        if include_bilingual_bridge and token in HINDI_TERM_MAP:
            tokens.append(HINDI_TERM_MAP[token])
    return tokens


def extract_keywords(text: str, top_k: int = 6) -> List[str]:
    """Extract top descriptive keywords from complaint text.

    Prioritizes domain-relevant terms and frequent non-stopword tokens.
    """
    tokens = tokenize(text, include_bilingual_bridge=True)
    if not tokens:
        return []

    counts = Counter(tokens)
    # Preserve order of importance (frequency then appearance)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], tokens.index(item[0])))
    return [word for word, _ in ranked[:top_k]]
