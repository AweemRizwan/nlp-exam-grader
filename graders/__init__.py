"""Grading engines. Every grader returns a dict:
``{"score": float, "confidence": float, "needs_review": bool, "feedback": str}``.
"""
from __future__ import annotations


def certainty(fraction: float) -> float:
    """Confidence for deterministic graders: 1.0 at all-or-nothing, 0.5 at a 50% match."""
    return 0.5 + abs(fraction - 0.5)


def result(score: float, confidence: float, feedback: list[str] | str, needs_review: bool = False) -> dict:
    """Build the common grader result dict."""
    if isinstance(feedback, list):
        feedback = "\n".join(feedback)
    return {
        "score": round(float(score), 2),
        "confidence": round(float(confidence), 3),
        "needs_review": bool(needs_review),
        "feedback": feedback,
    }
