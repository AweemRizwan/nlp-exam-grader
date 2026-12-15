"""Student portal: identify, answer each question with a type-specific widget, submit."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from database import db_manager as db
from graders.code_grader import DISABLED_MESSAGE, ENABLE_CODE_QUESTIONS


def bracket_status(text: str) -> tuple[bool, str]:
    """Live balance check for bracket trees (treats [] like ())."""
    depth = 0
    for ch in text.replace("[", "(").replace("]", ")"):
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            return False, "Unbalanced: a `)` closes nothing."
    if depth:
        return False, f"Unbalanced: {depth} unclosed `(`."
    return True, "Brackets balanced."


def _text(q: dict, key: str) -> str:
    return st.text_area("Your answer", key=key, height=160)


def _tree(q: dict, key: str) -> str:
    value = st.text_input("Bracketed tree, e.g. (S (NP (DT The) (NN cat)) (VP (VBD sat)))", key=key)
    if value:
        ok, msg = bracket_status(value)
        (st.success if ok else st.error)(msg)
    return value


def _code(q: dict, key: str) -> str:
    value = st.text_area("Python code", key=key, height=220, placeholder="import re\n\ndef ...")
    if value:
        st.code(value, language="python")
    return value


def _diagram(q: dict, key: str) -> str:
    st.caption("One row per directed edge. Label is optional.")
    df = st.data_editor(
        pd.DataFrame({"Source": [""], "Target": [""], "Label": [""]}),
        key=key, num_rows="dynamic",
    )
    rows = df.fillna("").astype(str)
    lines = [
        f"{r.Source.strip()} -> {r.Target.strip()}" + (f" : {r.Label.strip()}" if r.Label.strip() else "")
        for r in rows.itertuples()
        if r.Source.strip() and r.Target.strip()
    ]
    return "\n".join(lines)


WIDGETS = {"TEXT": _text, "TREE": _tree, "CODE": _code, "DIAGRAM": _diagram}


def render(exam: dict) -> None:
    st.header(exam["title"])
    if exam.get("description"):
        st.caption(exam["description"])

    if st.session_state.get("submitted_exam") == exam["id"]:
        st.success("Your answers have been submitted. You may close this page.")
        return

    c1, c2 = st.columns(2)
    name = c1.text_input("Full name")
    roll = c2.text_input("Roll number")

    questions = db.get_questions(exam["id"])
    if not questions:
        st.info("This exam has no questions yet.")
        return

    responses: dict[int, str] = {}
    for i, q in enumerate(questions, 1):
        with st.container(border=True):
            st.markdown(f"**Q{i}. [{q['question_type']}]** · {q['max_marks']:g} marks")
            st.markdown(q["prompt"])
            if q["question_type"] == "CODE" and not ENABLE_CODE_QUESTIONS:
                st.info(DISABLED_MESSAGE.split(":")[0] + ".")  # no input, nothing submitted
                continue
            responses[q["id"]] = WIDGETS[q["question_type"]](q, f"ans_{exam['id']}_{q['id']}")

    if st.button("Submit exam", type="primary"):
        if not name.strip() or not roll.strip():
            st.error("Enter your name and roll number before submitting.")
        elif db.submission_exists(exam["id"], roll.strip()):
            st.error(f"Roll number {roll.strip()} has already submitted this exam.")
        else:
            db.create_submission(exam["id"], name.strip(), roll.strip(), responses)
            st.session_state["submitted_exam"] = exam["id"]
            st.rerun()
