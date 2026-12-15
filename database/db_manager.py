"""SQLite schema, CRUD helpers and demo-exam seeding.

All functions open a short-lived connection, so they are safe to call from
Streamlit reruns and from plain scripts. ``DB_PATH`` is read at call time, which
lets tests point it at a temporary file.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

from graders.code_grader import ENABLE_CODE_QUESTIONS

DB_PATH: Path = Path(__file__).resolve().parent.parent / "exam_workspace.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS exams (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exam_id INTEGER NOT NULL REFERENCES exams(id) ON DELETE CASCADE,
    question_type TEXT NOT NULL CHECK (question_type IN ('TEXT', 'TREE', 'CODE', 'DIAGRAM')),
    prompt TEXT NOT NULL,
    reference_data TEXT NOT NULL,
    max_marks REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exam_id INTEGER NOT NULL REFERENCES exams(id) ON DELETE CASCADE,
    student_name TEXT NOT NULL,
    roll_number TEXT NOT NULL,
    submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id INTEGER NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
    question_id INTEGER NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
    student_response TEXT,
    ai_score REAL,
    final_score REAL,
    confidence REAL,
    needs_review BOOLEAN DEFAULT 0,
    feedback TEXT
);
"""

DEMO_TITLE = "NLP Midterm Demo Exam"


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """Yield a connection that commits on success, rolls back on error, and always closes."""
    with closing(sqlite3.connect(DB_PATH, check_same_thread=False)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            yield conn


def _rows(cur: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()]


def init_db(seed: bool = True) -> None:
    """Create tables if missing and seed the demo exam on first run."""
    with get_conn() as conn:
        conn.executescript(SCHEMA)
    if seed:
        seed_demo_exam()


# ---------------------------------------------------------------- exams
def create_exam(title: str, description: str = "") -> int:
    with get_conn() as conn:
        return conn.execute(
            "INSERT INTO exams (title, description) VALUES (?, ?)", (title, description)
        ).lastrowid


def list_exams() -> list[dict[str, Any]]:
    with get_conn() as conn:
        return _rows(conn.execute("SELECT * FROM exams ORDER BY id"))


# ---------------------------------------------------------------- questions
def add_question(
    exam_id: int, question_type: str, prompt: str, reference_data: dict | str, max_marks: float
) -> int:
    """Add a question. ``reference_data`` may be a dict (stored as JSON) or a JSON string."""
    if question_type == "CODE" and not ENABLE_CODE_QUESTIONS:
        raise ValueError("CODE questions are disabled (ENABLE_CODE_QUESTIONS = False).")
    ref = reference_data if isinstance(reference_data, str) else json.dumps(reference_data)
    json.loads(ref)  # reject invalid JSON before it reaches the DB
    with get_conn() as conn:
        return conn.execute(
            "INSERT INTO questions (exam_id, question_type, prompt, reference_data, max_marks)"
            " VALUES (?, ?, ?, ?, ?)",
            (exam_id, question_type, prompt, ref, float(max_marks)),
        ).lastrowid


def get_questions(exam_id: int) -> list[dict[str, Any]]:
    with get_conn() as conn:
        return _rows(
            conn.execute("SELECT * FROM questions WHERE exam_id = ? ORDER BY id", (exam_id,))
        )


# ---------------------------------------------------------------- submissions
def submission_exists(exam_id: int, roll_number: str) -> bool:
    with get_conn() as conn:
        return (
            conn.execute(
                "SELECT 1 FROM submissions WHERE exam_id = ? AND roll_number = ?",
                (exam_id, roll_number),
            ).fetchone()
            is not None
        )


def create_submission(
    exam_id: int, student_name: str, roll_number: str, responses: dict[int, str]
) -> int:
    """Store a submission and one ungraded answer row per ``{question_id: response}``."""
    with get_conn() as conn:
        sub_id = conn.execute(
            "INSERT INTO submissions (exam_id, student_name, roll_number) VALUES (?, ?, ?)",
            (exam_id, student_name, roll_number),
        ).lastrowid
        conn.executemany(
            "INSERT INTO answers (submission_id, question_id, student_response) VALUES (?, ?, ?)",
            [(sub_id, qid, resp) for qid, resp in responses.items()],
        )
        return sub_id


def get_answers(exam_id: int, ungraded_only: bool = False) -> list[dict[str, Any]]:
    """All answers for an exam joined with their submission and question."""
    sql = """
        SELECT a.*, s.student_name, s.roll_number, s.submitted_at,
               q.question_type, q.prompt, q.reference_data, q.max_marks
        FROM answers a
        JOIN submissions s ON s.id = a.submission_id
        JOIN questions q ON q.id = a.question_id
        WHERE s.exam_id = ?
    """
    if ungraded_only:
        sql += " AND a.ai_score IS NULL"
    with get_conn() as conn:
        return _rows(conn.execute(sql + " ORDER BY s.id, q.id", (exam_id,)))


def save_ai_grade(
    answer_id: int, score: float, confidence: float, needs_review: bool, feedback: str
) -> None:
    """Store an AI grade; ``final_score`` starts equal to the AI score."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE answers SET ai_score = ?, final_score = ?, confidence = ?,"
            " needs_review = ?, feedback = ? WHERE id = ?",
            (score, score, confidence, int(needs_review), feedback, answer_id),
        )


def override_final_score(answer_id: int, final_score: float, clear_flag: bool = True) -> None:
    """Teacher override of ``final_score``; optionally marks the answer as reviewed."""
    with get_conn() as conn:
        if clear_flag:
            conn.execute(
                "UPDATE answers SET final_score = ?, needs_review = 0 WHERE id = ?",
                (final_score, answer_id),
            )
        else:
            conn.execute(
                "UPDATE answers SET final_score = ? WHERE id = ?", (final_score, answer_id)
            )


# ---------------------------------------------------------------- seed
DEMO_QUESTIONS: list[tuple[str, str, dict, float]] = [
    (
        "TEXT",
        "Explain the difference between stemming and lemmatization.",
        {
            "rubric_points": [
                # Atomic, subject-first claims: NLI only credits a point if every part is entailed.
                {"point": "Stemming removes suffixes from words.", "weight": 1.0},
                {"point": "Lemmatization returns the dictionary form of a word.", "weight": 1.0},
                {"point": "Lemmatization uses a vocabulary and morphological analysis.", "weight": 2.0},
            ]
        },
        4.0,
    ),
    (
        "TREE",
        'Draw the constituency parse tree for "The dog barked" in bracket notation.',
        {"reference_tree": "(S (NP (DT The) (NN dog)) (VP (VBD barked)))"},
        3.0,
    ),
    (
        "CODE",
        "Write a Python function `extract_hashtags(text)` that uses `re` to return "
        "a list of all hashtags (e.g. '#nlp') in the order they appear.",
        {
            "reference_code": "import re\n\ndef extract_hashtags(text):\n    return re.findall(r'#\\w+', text)\n",
            "test_cases": [
                {"input_code": "extract_hashtags('I love #nlp and #AI')", "expected_output": "['#nlp', '#AI']"},
                {"input_code": "extract_hashtags('no tags here')", "expected_output": "[]"},
                {"input_code": "extract_hashtags('#one#two #three_3')", "expected_output": "['#one', '#two', '#three_3']"},
            ],
        },
        4.0,
    ),
    (
        "DIAGRAM",
        "Draw the standard NLP preprocessing pipeline as an edge list "
        "(one edge per line: `Source -> Target : Label`).",
        {
            "reference_edges": "Raw Text -> Tokenizer : text\n"
            "Tokenizer -> Stopword Filter : tokens\n"
            "Stopword Filter -> Stemmer : clean tokens"
        },
        3.0,
    ),
]


def seed_demo_exam() -> None:
    """Insert the demo exam once (idempotent)."""
    with get_conn() as conn:
        if conn.execute("SELECT 1 FROM exams WHERE title = ?", (DEMO_TITLE,)).fetchone():
            return
    exam_id = create_exam(DEMO_TITLE, "Pre-loaded sample exam covering every enabled question type.")
    for qtype, prompt, ref, marks in DEMO_QUESTIONS:
        if qtype == "CODE" and not ENABLE_CODE_QUESTIONS:
            continue
        add_question(exam_id, qtype, prompt, ref, marks)
