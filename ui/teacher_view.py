"""Teacher dashboard: create exams, auto-grade + review, analytics + CSV export."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from database import db_manager as db
from graders.code_grader import DISABLED_MESSAGE, ENABLE_CODE_QUESTIONS
from graders.router import grade_answer
from graders.tree_grader import parse_tree


# ---------------------------------------------------------------- tab 1
def _reference_builder(qtype: str) -> dict | None:
    """Type-specific rubric builder. Returns reference_data, or None if invalid."""
    if qtype == "TEXT":
        st.caption("Rubric points: one atomic claim per row, subject first (e.g. 'Stemming removes suffixes.'), with a relative weight.")
        df = st.data_editor(
            pd.DataFrame({"point": [""], "weight": [1.0]}), num_rows="dynamic", key="rb_text"
        )
        points = [
            {"point": str(r.point).strip(), "weight": float(r.weight) if pd.notna(r.weight) else 1.0}
            for r in df.itertuples() if str(r.point or "").strip()
        ]
        return {"rubric_points": points} if points else None

    if qtype == "TREE":
        tree = st.text_input("Reference tree", placeholder="(S (NP (DT The) (NN dog)) (VP (VBD barked)))", key="rb_tree")
        if not tree:
            return None
        try:
            parse_tree(tree)
        except ValueError:
            st.error("Reference tree has invalid bracket syntax.")
            return None
        return {"reference_tree": tree}

    if qtype == "CODE":
        ref_code = st.text_area("Reference solution", height=150, key="rb_code")
        st.caption("Test cases: `input_code` is run after the student's code; an expression's repr() is compared to `expected_output`.")
        df = st.data_editor(
            pd.DataFrame({"input_code": [""], "expected_output": [""]}), num_rows="dynamic", key="rb_tests"
        )
        tests = [
            {"input_code": str(r.input_code), "expected_output": str(r.expected_output or "")}
            for r in df.itertuples() if str(r.input_code or "").strip()
        ]
        return {"reference_code": ref_code, "test_cases": tests} if tests else None

    edges = st.text_area("Reference edges (one per line: `Source -> Target : Label`)", height=150, key="rb_edges")
    return {"reference_edges": edges} if edges.strip() else None


def tab_create(exam: dict | None) -> None:
    with st.form("new_exam", clear_on_submit=True):
        st.subheader("New exam")
        title = st.text_input("Title")
        desc = st.text_area("Description", height=80)
        if st.form_submit_button("Create exam") and title.strip():
            db.create_exam(title.strip(), desc.strip())
            st.success(f"Created '{title}'. Select it in the sidebar to add questions.")
            st.rerun()

    if exam is None:
        return
    st.divider()
    st.subheader(f"Add question to: {exam['title']}")
    types = ["TEXT", "TREE", "CODE", "DIAGRAM"] if ENABLE_CODE_QUESTIONS else ["TEXT", "TREE", "DIAGRAM"]
    qtype = st.selectbox("Question type", types)
    prompt = st.text_area("Question prompt", height=80, key="q_prompt")
    marks = st.number_input("Max marks", min_value=0.5, value=4.0, step=0.5)
    ref = _reference_builder(qtype)
    if st.button("Add question", type="primary"):
        if not prompt.strip() or ref is None:
            st.error("A prompt and a complete reference/rubric are required.")
        else:
            db.add_question(exam["id"], qtype, prompt.strip(), ref, marks)
            st.success("Question added.")

    questions = db.get_questions(exam["id"])
    if questions:
        st.subheader("Existing questions")
        for i, q in enumerate(questions, 1):
            with st.expander(f"Q{i} [{q['question_type']}] · {q['max_marks']:g} marks — {q['prompt'][:70]}"):
                if q["question_type"] == "CODE" and not ENABLE_CODE_QUESTIONS:
                    st.warning(DISABLED_MESSAGE.split(":")[0] + ". Students cannot answer it and it is excluded from totals.")
                st.json(json.loads(q["reference_data"]))


# ---------------------------------------------------------------- tab 2
def tab_grade(exam: dict) -> None:
    pending = db.get_answers(exam["id"], ungraded_only=True)
    st.write(f"**{len(pending)}** ungraded answer(s).")
    if st.button("Auto-Grade All Submissions", type="primary", disabled=not pending):
        bar = st.progress(0.0, text="Grading…")
        for i, a in enumerate(pending, 1):
            try:
                r = grade_answer(a["question_type"], a["student_response"], a["reference_data"], a["max_marks"])
            except Exception as e:  # one bad answer must not abort the whole batch
                r = {"score": 0.0, "confidence": 0.0, "needs_review": True, "feedback": f"Grader error: {e}"}
            db.save_ai_grade(a["id"], r["score"], r["confidence"], r["needs_review"], r["feedback"])
            bar.progress(i / len(pending), text=f"Graded {i}/{len(pending)}")
        st.success("Grading complete.")

    answers = [a for a in db.get_answers(exam["id"]) if a["ai_score"] is not None]
    if not answers:
        return
    flagged_only = st.toggle("Show only answers that need review", value=True)
    shown = [a for a in answers if a["needs_review"]] if flagged_only else answers
    if not shown:
        st.info("Nothing flagged for review. 🎉")

    for a in shown:
        with st.container(border=True):
            st.markdown(
                f"**{a['student_name']}** ({a['roll_number']}) · {a['question_type']} · "
                f"{a['prompt'][:80]}"
            )
            if a["needs_review"]:
                st.warning(f"Needs review — AI confidence {a['confidence']:.2f}")
            left, right = st.columns([3, 2])
            with left:
                st.caption("Student response")
                st.code(a["student_response"] or "(blank)", language="python" if a["question_type"] == "CODE" else None)
            with right:
                st.caption("AI feedback")
                st.text(a["feedback"] or "")
                new = st.number_input(
                    f"Final score (AI: {a['ai_score']:g} / {a['max_marks']:g})",
                    min_value=0.0, max_value=float(a["max_marks"]), step=0.5,
                    value=float(a["final_score"]), key=f"fs_{a['id']}",
                )
                if st.button("Save & mark reviewed", key=f"save_{a['id']}"):
                    db.override_final_score(a["id"], new)
                    st.rerun()


# ---------------------------------------------------------------- tab 3
def results_table(exam: dict) -> pd.DataFrame:
    """One row per submission with per-question final scores and totals."""
    df = pd.DataFrame(db.get_answers(exam["id"]))
    if df.empty or df["final_score"].isna().all():
        return pd.DataFrame()
    df = df[df["final_score"].notna()]
    qnum = {qid: f"Q{i}" for i, qid in enumerate(sorted(df["question_id"].unique()), 1)}
    df["question"] = df["question_id"].map(qnum)
    wide = df.pivot_table(
        index=["submission_id", "student_name", "roll_number"], columns="question",
        values="final_score", aggfunc="first",
    ).reset_index()
    wide["total"] = df.groupby("submission_id")["final_score"].sum(min_count=1).values
    wide["max_total"] = sum(
        q["max_marks"] for q in db.get_questions(exam["id"])
        if ENABLE_CODE_QUESTIONS or q["question_type"] != "CODE"
    )
    wide["percent"] = (wide["total"] / wide["max_total"] * 100).round(1)
    wide["flagged"] = df.groupby("submission_id")["needs_review"].sum().astype(int).values
    return wide.drop(columns="submission_id")


def tab_analytics(exam: dict) -> None:
    table = results_table(exam)
    if table.empty:
        st.info("No graded submissions yet.")
        return
    pass_mark = st.slider("Pass mark (%)", 0, 100, 40)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Submissions", len(table))
    c2.metric("Average score", f"{table['percent'].mean():.1f}%")
    c3.metric("Flagged answers", int(table["flagged"].sum()))
    c4.metric("Pass rate", f"{(table['percent'] >= pass_mark).mean() * 100:.0f}%")
    st.dataframe(table, hide_index=True)
    st.download_button(
        "Download Grades CSV", table.to_csv(index=False).encode("utf-8"),
        file_name=f"{exam['title'].replace(' ', '_')}_grades.csv", mime="text/csv",
    )


def render(exam: dict | None) -> None:
    st.header("Teacher Dashboard")
    t1, t2, t3 = st.tabs(["Create Exam", "Grade & Review", "Analytics & Export"])
    with t1:
        tab_create(exam)
    with t2:
        tab_grade(exam) if exam else st.info("Create or select an exam first.")
    with t3:
        tab_analytics(exam) if exam else st.info("Create or select an exam first.")
