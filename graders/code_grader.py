"""Python code grading: AST safety screen, sandboxed unit tests, AST-similarity partial credit."""
from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
from typing import Any

from graders import certainty, result

# Public deployments must never run student-submitted Python. Set to True only on a
# trusted, private machine. UI, DB seeding and this grader all read this one flag.
ENABLE_CODE_QUESTIONS = False
DISABLED_MESSAGE = "Not available in the public version: code questions are disabled, so this answer was not run or graded."

BLOCKED_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket",
    "importlib", "ctypes", "multiprocessing", "pathlib", "builtins", "pickle", "signal", "threading",
}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "__import__", "breakpoint", "globals", "vars"}
TIMEOUT_S = 3
PARTIAL_CAP = 0.25
_IGNORED_NODES = (ast.Module, ast.expr_context)


def find_violations(tree: ast.AST) -> list[str]:
    """Return human-readable reasons the code is unsafe to run (empty list = OK)."""
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [f"import {a.name}" for a in node.names if a.name.split(".")[0] in BLOCKED_MODULES]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in BLOCKED_MODULES:
                bad.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_CALLS | {"__builtins__"}:
            bad.append(f"use of {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            bad.append(f"dunder attribute access .{node.attr}")
    return bad


def ast_jaccard(code_a: str, code_b: str) -> float:
    """Jaccard similarity of the sets of AST node types in two programs."""
    def kinds(code: str) -> set[str]:
        return {type(n).__name__ for n in ast.walk(ast.parse(code)) if not isinstance(n, _IGNORED_NODES)}

    a, b = kinds(code_a), kinds(code_b)
    return len(a & b) / len(a | b) if a | b else 0.0


def _same_output(actual: str, expected: str) -> bool:
    """Exact match after strip, or equal Python literals (so spacing/quote style don't matter)."""
    actual, expected = actual.strip(), expected.strip()
    if actual == expected:
        return True
    try:
        return ast.literal_eval(actual) == ast.literal_eval(expected)
    except (ValueError, SyntaxError):
        return False


def _build_script(student_code: str, input_code: str) -> str:
    """Append the test call; a bare expression is printed with repr()."""
    try:
        ast.parse(input_code, mode="eval")
        call = f"print(repr({input_code}))"
    except SyntaxError:
        call = input_code
    return f"{student_code}\n\n{call}\n"


def run_test(student_code: str, test: dict[str, str]) -> tuple[bool, str]:
    """Run one test case in a separate, isolated interpreter. Returns (passed, detail)."""
    if not ENABLE_CODE_QUESTIONS:
        return False, DISABLED_MESSAGE
    script = _build_script(student_code, test["input_code"])
    # ponytail: AST blocklist + subprocess timeout is not a real sandbox; use a container/seccomp
    # jail if exams are ever open to untrusted, adversarial users.
    with tempfile.TemporaryDirectory() as cwd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", "-c", script],
                timeout=TIMEOUT_S, capture_output=True, text=True,
                encoding="utf-8", errors="replace", cwd=cwd,
            )
        except subprocess.TimeoutExpired:
            return False, f"timed out after {TIMEOUT_S}s"
    if proc.returncode != 0:
        last = (proc.stderr.strip().splitlines() or ["error"])[-1]
        return False, f"raised {last}"
    if _same_output(proc.stdout, test["expected_output"]):
        return True, "passed"
    return False, f"expected {test['expected_output'].strip()!r}, got {proc.stdout.strip()!r}"


def grade_code(
    student_code: str, reference_code: str, test_cases: list[dict[str, Any]], max_marks: float
) -> dict:
    """Proportional marks for passed tests, plus up to 25% of failed-test marks from AST similarity."""
    if not ENABLE_CODE_QUESTIONS:
        return result(0.0, 1.0, DISABLED_MESSAGE)
    if not student_code or not student_code.strip():
        return result(0.0, 1.0, "No answer submitted.")
    try:
        tree = ast.parse(student_code)
    except SyntaxError as e:
        return result(0.0, 1.0, f"Syntax error on line {e.lineno}: {e.msg}")

    violations = find_violations(tree)
    if violations:
        return result(0.0, 1.0, "Blocked unsafe code: " + ", ".join(sorted(set(violations))))

    feedback, passed = [], 0
    for i, test in enumerate(test_cases, 1):
        ok, detail = run_test(student_code, test)
        passed += ok
        feedback.append(f"{'✓' if ok else '✗'} Test {i}: {test['input_code']} — {detail}")

    total = len(test_cases)
    pass_frac = passed / total if total else 0.0
    fraction, review = pass_frac, False

    if passed < total:
        similarity = ast_jaccard(student_code, reference_code)
        partial = PARTIAL_CAP * (1 - pass_frac) * similarity
        if partial > 0:
            fraction += partial
            review = True
            feedback.append(
                f"Partial credit: AST similarity to reference {similarity:.0%} "
                f"(+{partial * max_marks:.2f} marks)."
            )

    feedback.insert(0, f"Passed {passed}/{total} tests.")
    return result(fraction * max_marks, certainty(pass_frac), feedback, needs_review=review)
