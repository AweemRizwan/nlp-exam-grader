"""Dispatch an answer to the grader for its question type.

``reference_data`` per type (JSON):
    TEXT:    {"rubric_points": [{"point": str, "weight": float}, ...]}
    TREE:    {"reference_tree": str}
    CODE:    {"reference_code": str, "test_cases": [{"input_code": str, "expected_output": str}, ...]}
    DIAGRAM: {"reference_edges": str}   # newline-separated "A -> B : label"
"""
from __future__ import annotations

import json
from typing import Any

from graders import result

REVIEW_BAND = (0.40, 0.70)


def grade_answer(question_type: str, student_response: str | None, reference_data: dict | str, max_marks: float) -> dict:
    """Grade one answer and apply the human-in-the-loop flag for borderline confidence."""
    ref: dict[str, Any] = json.loads(reference_data) if isinstance(reference_data, str) else reference_data
    response = student_response or ""

    if question_type == "CODE":  # grade_code handles blanks and refuses to run when disabled
        from graders.code_grader import grade_code
        out = grade_code(response, ref.get("reference_code", ""), ref.get("test_cases", []), max_marks)
    elif not response.strip():
        out = result(0.0, 1.0, "No answer submitted.")
    elif question_type == "TEXT":
        from graders.text_grader import grade_text  # lazy: avoids importing torch for other types
        out = grade_text(response, ref["rubric_points"], max_marks)
    elif question_type == "TREE":
        from graders.tree_grader import grade_tree
        out = grade_tree(response, ref["reference_tree"], max_marks)
    elif question_type == "DIAGRAM":
        from graders.diagram_grader import grade_diagram
        out = grade_diagram(response, ref["reference_edges"], max_marks)
    else:
        raise ValueError(f"Unknown question_type: {question_type!r}")

    low, high = REVIEW_BAND
    out["needs_review"] = out["needs_review"] or low <= out["confidence"] < high
    return out
