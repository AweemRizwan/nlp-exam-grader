# CLAUDE.md — Open-Source Multi-Modal NLP Exam Workspace & Auto-Grader

## 1. Project Overview & Goals
Build a 100% open-source, offline-capable web application for conducting and auto-grading NLP and Computer Science exams.
- **Target Hardware:** Windows 10/11, 8GB RAM, 256GB SSD, CPU-only (NO dedicated GPU).
- **Target Grading Fairness:** ≥ 90% agreement with human grading using point-by-point rubric decomposition, Natural Language Inference (NLI), structural tree edit distance, AST/sandboxed code testing, and graph topology matching—plus a Human-in-the-Loop confidence flagger for borderline scores.
- **Total Disk Footprint Target:** < 1.5 GB (including Python packages and cached Hugging Face weights).

---

## 2. Environment Setup & Dependency Rules (CRITICAL FOR 8GB WINDOWS)
When setting up the Python virtual environment or writing setup scripts/docs:
1. **Always install CPU-only PyTorch FIRST** using the exact URL below so Windows does not download the 2.5 GB CUDA GPU build:
   ```powershell
   pip install torch --index-url https://pytorch.org
   ```
2. **Do NOT put `torch` inside `requirements.txt`** (or pin it only after CPU torch is installed), so `sentence-transformers` uses the pre-installed ~200 MB CPU build instead of pulling the GPU version.
3. Keep `requirements.txt` strictly limited to lightweight packages:
   ```text
   streamlit>=1.32.0
   sentence-transformers>=2.6.0
   transformers>=4.38.0
   nltk>=3.8.1
   zss>=1.2.0
   networkx>=3.2.1
   pandas>=2.2.0
   scikit-learn>=1.4.0
   pytest>=8.0.0
   ```

---

## 3. Directory Structure
Create the following clean modular structure:
```text
nlp-exam-grader/
├── CLAUDE.md
├── requirements.txt
├── README.md
├── setup_windows.ps1          # One-click PowerShell setup script for Windows 10/11
├── app.py                     # Main Streamlit entry point & role switcher
├── database/
│   ├── __init__.py
│   └── db_manager.py          # SQLite schema, CRUD operations, seed demo exam
├── graders/
│   ├── __init__.py
│   ├── router.py              # Routes question_type to the appropriate grader
│   ├── text_grader.py         # Point-by-point NLI entailment + contradiction checker
│   ├── tree_grader.py         # Bracketed parse tree parser + zss Tree Edit Distance
│   ├── code_grader.py         # Unit test runner + Python AST structural similarity
│   └── diagram_grader.py      # NetworkX directed graph / FSA / flowchart matcher
├── ui/
│   ├── __init__.py
│   ├── teacher_view.py        # Create exams, trigger auto-grading, review flagged items, export CSV
│   └── student_view.py        # Take active exams with format-specific input widgets
└── tests/
    ├── test_graders.py        # Unit tests for all 4 grading engines
    └── evaluate_accuracy.py   # Benchmark script computing Accuracy & Cohen's Kappa vs human grades
```

---

## 4. Database Schema (`database/db_manager.py`)
Use Python built-in `sqlite3` (`exam_workspace.db`) with `check_same_thread=False` and context managers:
1. `exams`:
   - `id` (INTEGER PRIMARY KEY AUTOINCREMENT)
   - `title` (TEXT NOT NULL)
   - `description` (TEXT)
   - `created_at` (TIMESTAMP DEFAULT CURRENT_TIMESTAMP)
2. `questions`:
   - `id` (INTEGER PRIMARY KEY AUTOINCREMENT)
   - `exam_id` (INTEGER FOREIGN KEY -> exams.id)
   - `question_type` (TEXT CHECK IN `('TEXT', 'TREE', 'CODE', 'DIAGRAM')`)
   - `prompt` (TEXT NOT NULL)
   - `reference_data` (TEXT NOT NULL) — *JSON string storing rubric points, reference bracket tree, test cases/reference code, or expected graph edges*
   - `max_marks` (REAL NOT NULL)
3. `submissions`:
   - `id` (INTEGER PRIMARY KEY AUTOINCREMENT)
   - `exam_id` (INTEGER FOREIGN KEY -> exams.id)
   - `student_name` (TEXT NOT NULL)
   - `roll_number` (TEXT NOT NULL)
   - `submitted_at` (TIMESTAMP DEFAULT CURRENT_TIMESTAMP)
4. `answers`:
   - `id` (INTEGER PRIMARY KEY AUTOINCREMENT)
   - `submission_id` (INTEGER FOREIGN KEY -> submissions.id)
   - `question_id` (INTEGER FOREIGN KEY -> questions.id)
   - `student_response` (TEXT)
   - `ai_score` (REAL)
   - `final_score` (REAL)
   - `confidence` (REAL) — *0.0 to 1.0*
   - `needs_review` (BOOLEAN) — *True if confidence is between 0.40 and 0.70*
   - `feedback` (TEXT)

---

## 5. Grading Engine Specifications (`graders/`)

### A. `text_grader.py` (Point-by-Point NLI)
- Load `CrossEncoder('cross-encoder/nli-deberta-v3-small')` lazily using `@st.cache_resource` (with a pure-Python module-level singleton fallback so `pytest` and `evaluate_accuracy.py` work outside Streamlit).
- **Input:** `student_response` (str), `rubric_points` (list of dicts: `[{"point": "...", "weight": 1.0}]`), `max_marks` (float).
- **Logic:**
  - Split student response into sentences (fallback to full response if single sentence).
  - For each rubric point, pair `(student_sentence, rubric_point)` and predict NLI logits (`[contradiction, entailment, neutral]` — verify label mapping from `model.config.id2label`).
  - Apply softmax to get probabilities. Take max entailment across student sentences.
  - **Contradiction Penalty:** If contradiction probability > 0.65 on any sentence addressing the concept, award `0` for that point and append `"Contradiction detected"` to feedback.
  - **Scoring:**
    - `entailment >= 0.70` -> Full weight for that point (High confidence).
    - `0.40 <= entailment < 0.70` -> `0.5 * weight` and set `needs_review = True`.
    - `entailment < 0.40` -> `0.0` weight and list missing point in feedback.
  - Scale total earned weight proportionally to `max_marks` and return itemized feedback.

### B. `tree_grader.py` (Syntax / Parse Trees)
- **Input:** Bracketed strings, e.g., `(S (NP (DT The) (NN cat)) (VP (VBD sat)))` or `[S [NP [N Dogs]] [VP [V bark]]]`.
- Normalize square brackets `[` `]` to parentheses `(` `)` before parsing with `nltk.tree.Tree.fromstring()`.
- Handle malformed brackets gracefully: catch `ValueError`, award `0` marks, set `confidence = 1.0`, and return `"Invalid bracket syntax"` feedback.
- Convert `nltk.Tree` nodes to `zss.Node` objects and compute Zhang-Shasha Tree Edit Distance (`zss.simple_distance`).
- **Score Formula:** `max(0.0, 1.0 - (edit_distance / max(len(ref_nodes), len(student_nodes)))) * max_marks`.

### C. `code_grader.py` (Python NLP Code)
- **Input:** `student_code` (str), `reference_code` (str), `test_cases` (list of `{"input_code": "...", "expected_output": "..."}`), `max_marks` (float).
- **Execution Sandbox:** Inspect student code with `ast.parse()` first; block dangerous imports/calls (`os`, `sys`, `subprocess`, `shutil`, `socket`, `open`, `eval`, `exec`). Run each test case in an isolated `subprocess.run([sys.executable, "-c", combined_script], timeout=3, capture_output=True, text=True)`.
- **Partial Credit via AST:** Award proportional marks for passed unit tests. If some or all tests fail (and syntax is valid), compute Jaccard similarity of AST node types (`ast.For`, `ast.ListComp`, `ast.Call`, etc.) against `reference_code` to award up to 25% partial credit on failed tests, flagging `needs_review = True` if partial credit is triggered.

### D. `diagram_grader.py` (Flowcharts / State Machines / Architectures)
- **Input:** Edge-list format, one per line: `Source -> Target : Label` (or `Source -> Target` if unlabeled).
- Build directed graphs (`nx.DiGraph`) for both reference and student answers (case-insensitive normalized node and edge labels).
- Compute F1-score over matched nodes (40% weight) and matched labeled directed edges (60% weight).
- Return feedback listing missing nodes, missing edges, or wrong edge labels.

---

## 6. UI & UX Requirements (`ui/` & `app.py`)
- **Sidebar Navigation:** Role selector (`Student Portal` vs. `Teacher Dashboard`) + active exam selector + lightweight CPU/RAM status indicator.
- **Pre-loaded Sample Exam:** On first run, auto-seed a complete **"NLP Midterm Demo Exam"** containing:
  1. `TEXT` question: Difference between Stemming and Lemmatization (with 3 weighted rubric points).
  2. `TREE` question: Constituency parse tree for `"The dog barked"`.
  3. `CODE` question: Write a Python function `extract_hashtags(text)` using `re`.
  4. `DIAGRAM` question: Standard NLP Preprocessing Pipeline (`Raw Text -> Tokenizer : text -> Stopword Filter : tokens -> Stemmer : clean tokens`).
- **Student Portal:**
  - Enter Name & Roll Number -> Select Exam -> Render tailored input widget per question type (Text area, Bracket Tree input with live `(` `)` balance checker, Code editor box, Graph Edge editor) -> Submit.
- **Teacher Dashboard:**
  - **Tab 1 (Create Exam):** Form to create new exams and add questions of any of the 4 types with intuitive rubric builders.
  - **Tab 2 (Grade & Review):** One-click **"Auto-Grade All Submissions"** button with progress bar; highlights `needs_review` answers in yellow so teachers can inspect AI feedback and override `final_score` easily.
  - **Tab 3 (Analytics & Export):** Summary metrics (average score, flagged count, pass rate) + **"Download Grades CSV"** button.

---

## 7. Windows 10/11 Compatibility & Scripts
- Use `pathlib.Path` everywhere for Windows path safety.
- Keep all CSS/UI clean, responsive, and free of external CDN dependencies so it runs 100% offline once the Hugging Face model (`~550 MB`) is cached locally.
- Generate `setup_windows.ps1` containing:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  pip install torch --index-url https://pytorch.org
  pip install -r requirements.txt
  ```

---

## 8. Execution & Verification Instructions for Claude Code
1. Create all directories and files listed in Section 3.
2. Write clean, modular, type-hinted Python code with docstrings.
