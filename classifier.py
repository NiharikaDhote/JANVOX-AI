"""Civic Complaint Category Classifier using TF-IDF + Logistic Regression.

Trains an interpretable Scikit-learn text classification pipeline on the
synthetic training dataset (`datasets/civic_training_data.py`), saves the
model artifact with joblib, and exposes prediction + confidence scores.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

from ai_ml.preprocess import clean_text, tokenize
from datasets.civic_training_data import (
    CATEGORIES,
    CATEGORY_TO_DEPARTMENT,
    TRAINING_SAMPLES,
)

MODEL_VERSION = "tfidf-word-char-logreg-v1"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "category_classifier.joblib"


def _preprocessed_string(text: str) -> str:
    """Convert raw text into a space-joined normalized token string for vectorization."""
    tokens = tokenize(text, include_bilingual_bridge=True)
    return " ".join(tokens) if tokens else clean_text(text)


def build_pipeline() -> Pipeline:
    """Create a transparent TF-IDF (word + character n-grams) + Logistic Regression pipeline."""
    vectorizer = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    classifier = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("features", vectorizer), ("clf", classifier)])


def train_and_save_model(force_retrain: bool = False) -> Dict[str, Any]:
    """Train the classifier on the labeled training dataset and persist it to disk.

    Computes real 4-fold stratified cross-validation accuracy on the synthetic
    training set so metrics are genuine and never fabricated.
    """
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and not force_retrain:
        bundle = joblib.load(MODEL_PATH)
        return bundle["metadata"]

    texts = [_preprocessed_string(text) for text, _ in TRAINING_SAMPLES]
    labels = [label for _, label in TRAINING_SAMPLES]

    pipeline = build_pipeline()

    # Honest 4-fold cross-validation on our synthetic training corpus
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring="accuracy")

    # Fit final pipeline on all training samples
    pipeline.fit(texts, labels)

    metadata = {
        "model_version": MODEL_VERSION,
        "training_sample_count": len(TRAINING_SAMPLES),
        "categories": CATEGORIES,
        "cv_folds": 4,
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "note": (
            "Measured via 4-fold cross-validation on synthetic training samples "
            "(English + Hindi/Hinglish). Real-world citizen phrasing may vary."
        ),
    }

    joblib.dump({"pipeline": pipeline, "metadata": metadata}, MODEL_PATH)
    return metadata


_cached_bundle: Optional[Dict[str, Any]] = None


def load_model_bundle() -> Dict[str, Any]:
    """Load the trained model bundle from disk, training first if needed."""
    global _cached_bundle
    if _cached_bundle is None:
        if not MODEL_PATH.exists():
            train_and_save_model(force_retrain=True)
        _cached_bundle = joblib.load(MODEL_PATH)
    return _cached_bundle


def predict_category(text: str) -> Dict[str, Any]:
    """Predict civic complaint category, probability scores, and suggested department."""
    bundle = load_model_bundle()
    pipeline: Pipeline = bundle["pipeline"]
    processed = _preprocessed_string(text)

    if not processed.strip():
        return {
            "predicted_category": "Public Sanitation",
            "confidence_score": 0.0,
            "suggested_department_code": "SANIT",
            "suggested_department": "Public Health & Sanitation",
            "top_predictions": [],
            "model_version": MODEL_VERSION,
        }

    probs = pipeline.predict_proba([processed])[0]
    classes = list(pipeline.classes_)
    ranked = sorted(zip(classes, probs), key=lambda item: -item[1])

    best_category, best_prob = ranked[0]
    dept_code, dept_name = CATEGORY_TO_DEPARTMENT.get(
        best_category, ("SANIT", "Public Health & Sanitation")
    )

    return {
        "predicted_category": best_category,
        "confidence_score": round(float(best_prob), 4),
        "suggested_department_code": dept_code,
        "suggested_department": dept_name,
        "top_predictions": [
            {"category": cat, "probability": round(float(prob), 4)}
            for cat, prob in ranked[:3]
        ],
        "model_version": MODEL_VERSION,
    }
