"""Unit tests for the four grading engines, the router and the DB layer.

Run: ``pytest``. The real-model NLI test downloads ~550 MB on first run; it is
skipped automatically if the model cannot be loaded (e.g. offline, no cache).
"""
from __future__ import annotations

import numpy as np
import pytest

from graders import code_grader
from graders.code_grader import DISABLED_MESSAGE, ast_jaccard, grade_code, run_test
from graders.diagram_grader import grade_diagram, parse_edges
from graders.router import grade_answer
from graders.text_grader import grade_text, split_sentences
from graders.tree_grader import grade_tree

# ------------------------------------------------------------------ TREE
REF_TREE = "(S (NP (DT The) (NN dog)) (VP (VBD barked)))"


def test_tree_exact_match_and_square_brackets():
    assert grade_tree(REF_TREE, REF_TREE, 3)["score"] == 3
    assert grade_tree("[S [NP [DT The] [NN dog]] [VP [VBD barked]]]", REF_TREE, 3)["score"] == 3


def test_tree_malformed():
    for bad in ["(S (NP (DT The) (NN dog)) (VP (VBD barked))", "S NP VP", ""]:
        r = grade_tree(bad, REF_TREE, 3)
        assert r == {"score": 0.0, "confidence": 1.0, "needs_review": False, "feedback": "Invalid bracket syntax"}


def test_tree_partial_credit():
    r = grade_tree("(S (NP (DT The) (NN dog)) (VP (VBZ barks)))", REF_TREE, 3)
    assert 0 < r["score"] < 3
    # 2 relabels out of 9 nodes -> 1 - 2/9
    assert r["score"] == pytest.approx((1 - 2 / 9) * 3, abs=0.01)


# ------------------------------------------------------------------ CODE
@pytest.fixture(autouse=True)
def _enable_code_for_execution_tests(request, monkeypatch):
    """CODE questions are off by default (public build). The test_code_* tests check the
    execution engine itself, so they switch it on; every other test sees the real default."""
    if request.node.name.startswith("test_code_"):
        monkeypatch.setattr(code_grader, "ENABLE_CODE_QUESTIONS", True)


def test_disabled_code_never_executes(monkeypatch):
    assert code_grader.ENABLE_CODE_QUESTIONS is False  # shipped default

    def boom(*a, **k):
        raise AssertionError("student code must not be executed")

    monkeypatch.setattr(code_grader.subprocess, "run", boom)
    for code in [REF_CODE, "", "import os"]:
        r = grade_code(code, REF_CODE, TESTS, 4)
        assert (r["score"], r["feedback"]) == (0.0, DISABLED_MESSAGE)
        assert grade_answer("CODE", code, {"reference_code": REF_CODE, "test_cases": TESTS}, 4)["feedback"] == DISABLED_MESSAGE
    assert run_test(REF_CODE, TESTS[0]) == (False, DISABLED_MESSAGE)


REF_CODE = "import re\n\ndef extract_hashtags(text):\n    return re.findall(r'#\\w+', text)\n"
TESTS = [
    {"input_code": "extract_hashtags('I love #nlp and #AI')", "expected_output": "['#nlp', '#AI']"},
    {"input_code": "extract_hashtags('none')", "expected_output": "[]"},
]


def test_code_correct_solution():
    r = grade_code(REF_CODE, REF_CODE, TESTS, 4)
    assert r["score"] == 4 and not r["needs_review"] and r["confidence"] == 1.0


def test_code_literal_equivalent_output():
    tests = [{"input_code": "extract_hashtags('#a #b')", "expected_output": '["#a","#b"]'}]
    assert grade_code(REF_CODE, REF_CODE, tests, 1)["score"] == 1


@pytest.mark.parametrize("code", [
    "import os\ndef extract_hashtags(t): return os.listdir('.')",
    "from subprocess import run\ndef extract_hashtags(t): return []",
    "def extract_hashtags(t): return open('x').read()",
    "def extract_hashtags(t): return eval('1')",
    "def extract_hashtags(t): return ().__class__.__bases__",
])
def test_code_blocks_dangerous(code):
    r = grade_code(code, REF_CODE, TESTS, 4)
    assert r["score"] == 0 and r["feedback"].startswith("Blocked unsafe code")


def test_code_syntax_error():
    r = grade_code("def extract_hashtags(text) return []", REF_CODE, TESTS, 4)
    assert r["score"] == 0 and "Syntax error" in r["feedback"]


def test_code_partial_credit_flags_review():
    wrong = "import re\n\ndef extract_hashtags(text):\n    return re.findall(r'#[a-z]+', text)\n"
    r = grade_code(wrong, REF_CODE, TESTS, 4)
    # passes the empty test only: 2 marks + up to 25% of the remaining 2 marks
    assert 2 < r["score"] <= 2.5 and r["needs_review"]


def test_code_timeout():
    r = grade_code("def extract_hashtags(t):\n    while True: pass", REF_CODE, TESTS[:1], 4)
    assert "timed out" in r["feedback"] and r["score"] <= 1.0


def test_ast_jaccard_bounds():
    assert ast_jaccard(REF_CODE, REF_CODE) == 1.0
    assert 0 <= ast_jaccard("x = 1", REF_CODE) < 1


# ------------------------------------------------------------------ DIAGRAM
REF_EDGES = "Raw Text -> Tokenizer : text\nTokenizer -> Stopword Filter : tokens\nStopword Filter -> Stemmer : clean tokens"


def test_diagram_exact_case_insensitive_and_chain():
    assert grade_diagram(REF_EDGES.upper(), REF_EDGES, 3)["score"] == 3
    chain = "raw text -> tokenizer : text -> stopword filter : tokens -> stemmer : clean tokens"
    assert grade_diagram(chain, REF_EDGES, 3)["score"] == 3


def test_diagram_wrong_label_and_missing_edge():
    student = "Raw Text -> Tokenizer : words\nTokenizer -> Stopword Filter : tokens"
    r = grade_diagram(student, REF_EDGES, 3)
    assert 0 < r["score"] < 3
    assert "Wrong label on raw text -> tokenizer" in r["feedback"]
    assert "Missing edge: stopword filter -> stemmer" in r["feedback"]
    assert "Missing node: stemmer" in r["feedback"]


def test_diagram_unparseable():
    assert grade_diagram("just some words", REF_EDGES, 3)["score"] == 0
    g, bad = parse_edges("A -> B\nnonsense")
    assert list(g.edges) == [("a", "b")] and bad == ["nonsense"]


# ------------------------------------------------------------------ TEXT (fake model: tests scoring logic)
class FakeNLI:
    """Returns fixed [contradiction, entailment, neutral] probs keyed by hypothesis."""

    def __init__(self, table: dict[str, tuple[float, float, float]]):
        self.table = table

    def predict(self, pairs, **_):
        return np.array([self.table[h] for _, h in pairs])


RUBRIC = [{"point": "Stemming removes suffixes.", "weight": 1.0},
          {"point": "Lemmatization returns dictionary forms.", "weight": 1.0},
          {"point": "Lemmatization is slower than stemming.", "weight": 2.0}]


def test_text_thresholds_and_scaling():
    model = FakeNLI({
        RUBRIC[0]["point"]: (0.01, 0.95, 0.04),   # full
        RUBRIC[1]["point"]: (0.05, 0.55, 0.40),   # borderline -> half + review
        RUBRIC[2]["point"]: (0.10, 0.10, 0.80),   # missing
    })
    r = grade_text("Stemming chops suffixes. Lemmatization uses dictionaries.", RUBRIC, 8, model=model)
    assert r["score"] == pytest.approx((1 + 0.5) / 4 * 8)
    assert r["needs_review"]
    assert "Missing: Lemmatization is slower" in r["feedback"]


def test_text_contradiction_penalty():
    model = FakeNLI({p["point"]: (0.90, 0.05, 0.05) for p in RUBRIC})
    r = grade_text("Stemming adds suffixes to words.", RUBRIC[:1], 2, model=model)
    assert r["score"] == 0 and "Contradiction detected" in r["feedback"]


def test_split_sentences():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("no punctuation") == ["no punctuation"]


# ------------------------------------------------------------------ TEXT (real model)
@pytest.fixture(scope="module")
def real_model():
    from graders import text_grader
    try:
        return text_grader.get_model()
    except Exception as e:  # noqa: BLE001 - offline / not cached
        pytest.skip(f"NLI model unavailable: {e}")


def test_text_real_model_orders_answers(real_model):
    rubric = [{"point": "Stemming removes word suffixes using heuristic rules.", "weight": 1.0},
              {"point": "Lemmatization returns the dictionary base form of a word.", "weight": 1.0}]
    good = ("Stemming removes word suffixes using crude heuristic rules. "
            "Lemmatization returns the dictionary base form of a word, called the lemma.")
    bad = "Both are tokenization techniques used for splitting sentences into words."
    g, b = grade_text(good, rubric, 2, model=real_model), grade_text(bad, rubric, 2, model=real_model)
    assert g["score"] > b["score"]
    assert g["score"] >= 1.5


# ------------------------------------------------------------------ ROUTER
def test_router_blank_and_review_band():
    assert grade_answer("TREE", "  ", {"reference_tree": REF_TREE}, 3)["score"] == 0
    # 50% diagram match -> certainty 0.5 -> flagged by the router band
    half = grade_answer("DIAGRAM", "A -> B", {"reference_edges": "A -> B\nC -> D"}, 2)
    assert half["needs_review"]
    with pytest.raises(ValueError):
        grade_answer("AUDIO", "x", {}, 1)


# ------------------------------------------------------------------ DB
def test_db_seed_submit_grade(tmp_path, monkeypatch):
    from database import db_manager as db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    db.init_db()
    db.init_db()  # idempotent seed
    exams = db.list_exams()
    assert [e["title"] for e in exams] == [db.DEMO_TITLE]
    qs = db.get_questions(exams[0]["id"])
    assert [q["question_type"] for q in qs] == ["TEXT", "TREE", "DIAGRAM"]  # CODE disabled
    with pytest.raises(ValueError):
        db.add_question(exams[0]["id"], "CODE", "p", {"reference_code": "", "test_cases": []}, 1)

    db.create_submission(exams[0]["id"], "Ada", "R1", {q["id"]: "x" for q in qs})
    assert db.submission_exists(exams[0]["id"], "R1")
    pending = db.get_answers(exams[0]["id"], ungraded_only=True)
    assert len(pending) == 3
    db.save_ai_grade(pending[0]["id"], 2.0, 0.5, True, "fb")
    db.override_final_score(pending[0]["id"], 3.0)
    row = db.get_answers(exams[0]["id"])[0]
    assert (row["ai_score"], row["final_score"], row["needs_review"]) == (2.0, 3.0, 0)
    assert len(db.get_answers(exams[0]["id"], ungraded_only=True)) == 2
