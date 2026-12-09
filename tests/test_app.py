"""UI tests for the landing screen and the password-guarded teacher dashboard."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from database import db_manager as db

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch) -> AppTest:
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "ui.db")
    st.cache_resource.clear()  # app's _init_once must create tables in this test's fresh DB
    return AppTest.from_file(APP, default_timeout=60)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _login(at: AppTest, password: str) -> AppTest:
    at.text_input[0].input(password)
    return next(b for b in at.button if b.label == "Unlock").click().run()


def test_landing_shows_both_roles_and_no_dashboard(app):
    app.secrets["teacher_password"] = "s3cret"
    at = app.run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert "Enter as Student" in labels and "Unlock" in labels
    assert len(at.tabs) == 0


def test_student_entry(app):
    app.secrets["teacher_password"] = "s3cret"
    at = _button(app.run(), "Enter as Student").click().run()
    assert not at.exception
    assert [t.label for t in at.text_input][:2] == ["Full name", "Roll number"]
    assert len(at.tabs) == 0


def test_teacher_wrong_then_right_password_then_logout(app):
    app.secrets["teacher_password"] = "s3cret"
    at = _login(app.run(), "nope")
    assert "Incorrect password." in [e.value for e in at.error]
    assert len(at.tabs) == 0

    at = _login(at, "s3cret")
    assert not at.exception
    assert len(at.tabs) == 3

    at = _button(at, "Switch role / Log out").click().run()
    assert len(at.tabs) == 0 and "Enter as Student" in [b.label for b in at.button]


def test_teacher_locked_without_secret(app):
    at = app.run()
    assert not at.exception
    assert "Unlock" not in [b.label for b in at.button]
    assert any("secrets.toml" in e.value for e in at.error)
