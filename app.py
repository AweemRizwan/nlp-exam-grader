"""Streamlit entry point: `streamlit run app.py`."""
from __future__ import annotations

import hmac
import time

import psutil
import streamlit as st

from database import db_manager as db
from ui import student_view, teacher_view

st.set_page_config(page_title="NLP Exam Grader", page_icon="📝", layout="wide")

SECRETS_HELP = (
    "Teacher password is not configured. Create `.streamlit/secrets.toml` in the app folder "
    "containing one line:\n\n`teacher_password = 'your-password'`\n\nthen reload this page."
)


@st.cache_resource
def _init_once() -> bool:
    db.init_db()
    return True


def _teacher_password() -> str | None:
    """Configured teacher password, or None if secrets.toml / the key is missing."""
    try:
        return st.secrets["teacher_password"] or None
    except Exception:  # missing file, missing key, or malformed TOML: keep the dashboard locked
        return None


def landing() -> None:
    """Role chooser shown before anything else. Teacher entry requires the password."""
    st.title("📝 NLP Exam Grader")
    st.write("Choose how you want to enter.")
    left, right = st.columns(2)

    with left.container(border=True):
        st.subheader("🎓 Student")
        st.caption("Take an exam.")
        if st.button("Enter as Student", type="primary", width="stretch"):
            st.session_state["role"] = "student"
            st.rerun()

    with right.container(border=True):
        st.subheader("🧑‍🏫 Teacher")
        st.caption("Create exams, grade and review, export results.")
        expected = _teacher_password()
        if expected is None:
            st.error(SECRETS_HELP)
            return
        with st.form("teacher_login"):
            entered = st.text_input("Teacher password", type="password")
            if st.form_submit_button("Unlock", width="stretch"):
                if hmac.compare_digest(entered.encode(), str(expected).encode()):
                    st.session_state["role"] = "teacher"
                    st.rerun()
                time.sleep(1)  # slow down password guessing
                st.error("Incorrect password.")


def sidebar(role: str) -> dict | None:
    """Signed-in role with logout, exam selector and system status. Returns the active exam."""
    with st.sidebar:
        st.title("📝 NLP Exam Grader")
        st.caption(f"Signed in as **{role.title()}**")
        if st.button("Switch role / Log out"):
            st.session_state["role"] = None
            st.rerun()

        exams = db.list_exams()
        exam = st.selectbox("Active exam", exams, format_func=lambda e: e["title"]) if exams else None

        st.divider()
        mem = psutil.virtual_memory()
        st.caption("System status")
        st.progress(psutil.cpu_percent() / 100, text=f"CPU {psutil.cpu_percent():.0f}%")
        st.progress(mem.percent / 100, text=f"RAM {mem.used / 2**30:.1f} / {mem.total / 2**30:.1f} GB")
    return exam


def main() -> None:
    _init_once()
    role = st.session_state.get("role")
    if role is None:
        landing()
        return
    exam = sidebar(role)
    if role == "teacher":  # only set after a correct password in landing()
        teacher_view.render(exam)
    elif exam is None:
        st.info("No exams yet. Ask your teacher to create one.")
    else:
        student_view.render(exam)


main()
