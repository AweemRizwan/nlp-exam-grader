"""Benchmark auto-grader agreement with human grades.

Usage:
    python tests/evaluate_accuracy.py                 # built-in sample set (demo exam questions)
    python tests/evaluate_accuracy.py --csv grades.csv

CSV columns: question_type, reference_data (JSON), max_marks, student_response, human_score.

Metrics:
    Accuracy  - share of answers where |AI - human| <= tolerance * max_marks (default 10%).
    Cohen's κ - agreement on grade bands (low < 1/3, mid < 2/3, high), chance-corrected.
    MAE       - mean absolute error as % of max marks.

The built-in set is a small illustrative sample with grades assigned by the
developer as a reference teacher. Replace it with real, independently
human-graded answers before trusting the numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.db_manager import DEMO_QUESTIONS  # noqa: E402
from graders.code_grader import ENABLE_CODE_QUESTIONS  # noqa: E402
from graders.router import grade_answer  # noqa: E402

REF = {qtype: (ref, marks) for qtype, _, ref, marks in DEMO_QUESTIONS}

SAMPLES: list[tuple[str, str, float]] = [
    # ---- TEXT (4 marks; rubric weights 1, 1, 2)
    ("TEXT", "Stemming chops off word suffixes using simple heuristic rules, so 'studies' becomes 'studi'. "
             "Lemmatization returns the dictionary base form (lemma) of a word, like 'study'. "
             "Lemmatization relies on a vocabulary and morphological analysis, whereas stemming does not.", 4.0),
    ("TEXT", "Stemming removes suffixes from words using rules.", 1.0),
    ("TEXT", "Stemming uses a dictionary to find the correct base word, while lemmatization just cuts off the ends of words.", 0.0),
    ("TEXT", "Stemming cuts word endings with rules. Lemmatization gives the dictionary form of the word.", 2.0),
    ("TEXT", "Tokenization splits text into tokens.", 0.0),
    ("TEXT", "A stemmer strips affixes heuristically, which can produce non-words. A lemmatizer maps each word to "
             "its canonical dictionary form using a lexicon and morphological analysis of the word.", 4.0),
    # ---- TREE (3 marks)
    ("TREE", "(S (NP (DT The) (NN dog)) (VP (VBD barked)))", 3.0),
    ("TREE", "[S [NP [DT the] [NN dog]] [VP [VBD barked]]]", 3.0),
    ("TREE", "(S (NP (DT The) (VB dog)) (VP (VBD barked)))", 2.5),
    ("TREE", "(S The dog barked)", 1.0),
    ("TREE", "(S (NP (DT The) (NN dog) (VP (VBD barked))", 0.0),
    # ---- CODE (4 marks; 3 tests)
    ("CODE", "import re\n\ndef extract_hashtags(text):\n    return re.findall(r'#\\w+', text)\n", 4.0),
    ("CODE", "def extract_hashtags(text):\n    return [w for w in text.split() if w.startswith('#')]\n", 2.5),
    ("CODE", "import re\ndef extract_hashtags(text)\n    return re.findall('#\\w+', text)\n", 0.0),
    ("CODE", "import re\n\ndef extract_hashtags(text):\n    return re.findall(r'#[A-Za-z]+', text)\n", 3.0),
    ("CODE", "import os\n\ndef extract_hashtags(text):\n    return os.popen('echo').read()\n", 0.0),
    ("CODE", "import re\n\ndef extract_hashtags(text):\n    return ' '.join(re.findall(r'#\\w+', text))\n", 2.0),
    # ---- DIAGRAM (3 marks)
    ("DIAGRAM", "Raw Text -> Tokenizer : text\nTokenizer -> Stopword Filter : tokens\nStopword Filter -> Stemmer : clean tokens", 3.0),
    ("DIAGRAM", "raw text -> tokenizer : text -> stopword filter : tokens -> stemmer : clean tokens", 3.0),
    ("DIAGRAM", "Raw Text -> Tokenizer : text\nTokenizer -> Stopword Filter : tokens", 2.0),
    ("DIAGRAM", "Raw Text -> Tokenizer : string\nTokenizer -> Stopword Filter : words\nStopword Filter -> Stemmer : list", 1.5),
    ("DIAGRAM", "Stemmer -> Stopword Filter\nStopword Filter -> Tokenizer\nTokenizer -> Raw Text", 1.0),
]


def band(score: float, max_marks: float) -> int:
    frac = score / max_marks if max_marks else 0.0
    return 0 if frac < 1 / 3 else 1 if frac < 2 / 3 else 2


def load(csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        return pd.read_csv(csv_path)
    return pd.DataFrame(
        [{"question_type": t, "reference_data": REF[t][0], "max_marks": REF[t][1],
          "student_response": resp, "human_score": human} for t, resp, human in SAMPLES
         if ENABLE_CODE_QUESTIONS or t != "CODE"]
    )


def evaluate(df: pd.DataFrame, tolerance: float = 0.10) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        ref = r.reference_data if isinstance(r.reference_data, dict) else json.loads(r.reference_data)
        out = grade_answer(r.question_type, r.student_response, ref, float(r.max_marks))
        rows.append({
            "type": r.question_type, "human": r.human_score, "ai": out["score"], "max": r.max_marks,
            "agree": abs(out["score"] - r.human_score) <= tolerance * r.max_marks,
            "flagged": out["needs_review"], "confidence": out["confidence"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", help="CSV of human-graded answers")
    parser.add_argument("--tolerance", type=float, default=0.10, help="agreement tolerance as fraction of max marks")
    args = parser.parse_args()

    res = evaluate(load(args.csv), args.tolerance)
    human_b = [band(h, m) for h, m in zip(res.human, res["max"])]
    ai_b = [band(a, m) for a, m in zip(res.ai, res["max"])]
    kappa = cohen_kappa_score(human_b, ai_b)
    mae = ((res.ai - res.human).abs() / res["max"]).mean() * 100
    unflagged = res[~res.flagged]

    pd.set_option("display.width", 120)
    print(res.to_string(index=False))
    print("\nPer type accuracy:\n" + res.groupby("type")["agree"].mean().map("{:.0%}".format).to_string())
    print(f"\nAnswers:                {len(res)}")
    print(f"Accuracy (±{args.tolerance:.0%} max):   {res.agree.mean():.1%}")
    print(f"Cohen's kappa (bands):  {kappa:.3f}")
    print(f"MAE:                    {mae:.1f}% of max marks")
    print(f"Flagged for review:     {res.flagged.sum()}")
    if len(unflagged):
        print(f"Accuracy on unflagged:  {unflagged.agree.mean():.1%}  (what ships without human review)")


if __name__ == "__main__":
    main()
