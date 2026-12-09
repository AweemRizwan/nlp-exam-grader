"""Point-by-point rubric grading with an NLI cross-encoder.

Each rubric point is a hypothesis; each student sentence is a premise. A point is
earned when some sentence entails it, and forfeited when a sentence that talks
about the same concept contradicts it.
"""
from __future__ import annotations

import re
from typing import Any, Protocol

import numpy as np

from graders import result

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
FULL, PARTIAL = 0.70, 0.40
CONTRADICTION = 0.65

# Small inline list so concept-overlap works offline without nltk downloads.
_STOPWORDS = set(
    "a an the and or but of to in on for with by from as at is are was were be been being it its "
    "this that these those which who whom whose what when where how why than then so such not no "
    "do does did can could will would should may might must has have had into onto over under "
    "while whereas also only just very more most less each every any some all both either neither".split()
)


class NLIModel(Protocol):
    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> Any: ...


_MODEL: Any = None


def _load_model() -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(MODEL_NAME, device="cpu")


def get_model() -> Any:
    """Load the cross-encoder once. Uses ``st.cache_resource`` inside Streamlit,
    a module-level singleton everywhere else (pytest, CLI scripts)."""
    global _MODEL
    if _MODEL is None:
        try:
            import streamlit as st
            from streamlit.runtime import exists as in_streamlit

            if in_streamlit():
                _MODEL = st.cache_resource(show_spinner="Loading NLI model…")(_load_model)()
        except ImportError:
            pass
        if _MODEL is None:
            _MODEL = _load_model()
    return _MODEL


def _label_index(model: Any) -> dict[str, int]:
    """Map 'contradiction'/'entailment'/'neutral' to logit columns via id2label."""
    config = getattr(getattr(model, "model", None), "config", None) or getattr(model, "config", None)
    id2label = getattr(config, "id2label", None) or {0: "contradiction", 1: "entailment", 2: "neutral"}
    return {str(label).lower(): int(i) for i, label in id2label.items()}


def split_sentences(text: str) -> list[str]:
    """Regex sentence splitter (no punkt download needed)."""
    parts = [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]
    return parts or [text.strip()]


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOPWORDS and len(w) > 2}


def _same_word(a: str, b: str) -> bool:
    """Crude stem match: 'stemmer'/'stemming', 'lemmatizer'/'lemmatization', 'word'/'words'."""
    return a[:5] == b[:5] or a.startswith(b) or b.startswith(a)


def _subject(point: str) -> str | None:
    """First content word of a rubric point, e.g. 'stemming' in 'Stemming removes suffixes.'"""
    words = [w for w in re.findall(r"[a-z]+", point.lower()) if w not in _STOPWORDS and len(w) > 2]
    return words[0] if words else None


def _mentions(text: str, word: str | None) -> bool:
    """True if ``text`` mentions ``word`` (stem-matched). No subject means no gate."""
    return word is None or any(_same_word(w, word) for w in _content_words(text))


def grade_text(
    student_response: str,
    rubric_points: list[dict[str, Any]],
    max_marks: float,
    model: NLIModel | None = None,
) -> dict:
    """Grade free text against weighted rubric points.

    Args:
        student_response: The student's answer.
        rubric_points: ``[{"point": "...", "weight": 1.0}, ...]``.
        max_marks: Marks for the whole question.
        model: Optional injected NLI model (anything with a CrossEncoder-like ``predict``).
    """
    if not student_response or not student_response.strip():
        return result(0.0, 1.0, "No answer submitted.")
    if not rubric_points:
        return result(0.0, 0.0, "No rubric points configured.", needs_review=True)

    model = model or get_model()
    idx = _label_index(model)
    c_i, e_i = idx["contradiction"], idx["entailment"]

    sentences = split_sentences(student_response)
    # The whole answer is an extra premise for points that span several sentences.
    premises = sentences + ([student_response.strip()] if len(sentences) > 1 else [])

    pairs = [(p, rp["point"]) for rp in rubric_points for p in premises]
    probs = np.asarray(model.predict(pairs, apply_softmax=True, show_progress_bar=False))
    probs = probs.reshape(len(rubric_points), len(premises), -1)

    total_weight = sum(float(rp.get("weight", 1.0)) for rp in rubric_points)
    earned, confidences, feedback, review = 0.0, [], [], False

    for rp, point_probs in zip(rubric_points, probs):
        point, weight = rp["point"], float(rp.get("weight", 1.0))
        # Only premises that mention the point's subject count. The small NLI model scores
        # "Stemming does X" vs "Lemmatization does Y" as a contradiction, and sometimes as
        # entailment for off-topic text. The whole-answer premise still covers pronouns.
        # ponytail: subject = first content word, so rubric points must be written subject-first.
        subject = _subject(point)
        on_topic = [j for j, p in enumerate(premises) if _mentions(p, subject)]
        entail = max((float(point_probs[j, e_i]) for j in on_topic), default=0.0)
        contra = max((float(point_probs[j, c_i]) for j in on_topic if j < len(sentences)), default=0.0)

        # A sentence that entails the point outranks a contradiction from another sentence.
        if contra > CONTRADICTION and entail < FULL:
            feedback.append(f"✗ Contradiction detected: {point} (0/{weight:g})")
            confidences.append(contra)
        elif entail >= FULL:
            earned += weight
            feedback.append(f"✓ {point} ({weight:g}/{weight:g})")
            confidences.append(entail)
        elif entail >= PARTIAL:
            earned += 0.5 * weight
            review = True
            feedback.append(f"~ Partially addressed: {point} ({0.5 * weight:g}/{weight:g}, entailment {entail:.2f})")
            confidences.append(entail)
        else:
            feedback.append(f"✗ Missing: {point} (0/{weight:g})")
            confidences.append(1.0 - entail)

    score = earned / total_weight * max_marks if total_weight else 0.0
    # ponytail: min over points = most uncertain point decides; per-point flags would be finer-grained.
    return result(score, min(confidences), feedback, needs_review=review)
