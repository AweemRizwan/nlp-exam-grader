# NLP Exam Workspace & Auto-Grader

Offline, CPU-only Streamlit app for running and auto-grading NLP / CS exams.
Four question types, each with its own grader:

| Type    | Grader | Method |
|---------|--------|--------|
| TEXT    | `graders/text_grader.py`    | Point-by-point NLI (`cross-encoder/nli-deberta-v3-small`) with a contradiction penalty |
| TREE    | `graders/tree_grader.py`    | Bracketed parse tree, Zhang-Shasha tree edit distance |
| CODE    | `graders/code_grader.py`    | AST safety screen, unit tests in a subprocess (3 s timeout), AST Jaccard partial credit |
| DIAGRAM | `graders/diagram_grader.py` | Edge list to `networkx.DiGraph`, 0.4 × node F1 + 0.6 × labeled-edge F1 |

Answers whose confidence falls in 0.40–0.70, or that got borderline/partial credit, are flagged for teacher review.

## Running on a new machine (fresh clone)

### Prerequisites

- Windows 10 or 11. `setup_windows.ps1` is a PowerShell script. On macOS or Linux, run the same steps by hand.
- Python 3.10 or newer, from [python.org](https://www.python.org/downloads/). During install, tick **"Add python.exe to PATH"**. Tested with Python 3.13.
- Git, to clone the repository.
- Internet access for the first setup only. It downloads about 1.2 GB: CPU PyTorch, the Python packages and the NLI model.
- About 2.5 GB of free disk space and 8 GB of RAM.

### Steps

1. Clone the repository and open its folder:
   ```powershell
   git clone <repository-url>
   cd <repository-folder>
   ```
2. Run the setup script. It takes 10–20 minutes, depending on your connection.
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
   ```
   The script does the following:
   - creates the `venv` virtual environment;
   - installs CPU-only PyTorch first (from `https://download.pytorch.org/whl/cpu`), then `requirements.txt`;
   - downloads the NLI model (~550 MB) to the Hugging Face cache;
   - asks you to choose a teacher password and saves it to `.streamlit\secrets.toml`.
3. Start the app:
   ```powershell
   .\venv\Scripts\streamlit run app.py
   ```
   Your browser opens at `http://localhost:8501`. On first run the app creates `exam_workspace.db` and seeds the **NLP Midterm Demo Exam**.
4. Optional: check the install by running the tests:
   ```powershell
   .\venv\Scripts\python -m pytest
   ```

After setup, the app runs fully offline. To start it again later, run only step 3.

### What is not in the repository

`.gitignore` excludes these files, so a fresh clone does not have them:

| File | What to do on a new machine |
|---|---|
| `venv/` | `setup_windows.ps1` creates it. |
| `.streamlit/secrets.toml` | `setup_windows.ps1` creates it. You can also write it by hand (see [Teacher password](#teacher-password)). |
| `exam_workspace.db` | The app creates a new one with only the demo exam. To move your real exams and submissions, copy this file from the old machine into the project folder. |

## Usage

The app opens on a landing screen where you choose **Student** or **Teacher**. The Teacher Dashboard needs a password. Use **Switch role / Log out** in the sidebar to return to the landing screen.

### Teacher password

`setup_windows.ps1` asks for the password once and saves it in `.streamlit/secrets.toml`. To set or change it by hand, edit that file so it contains one line:

```toml
teacher_password = 'your-password'
```

Then reload the page. If the file is missing, the Teacher option stays locked and shows these instructions. Keep this file private, and do not commit it.

The Streamlit **Deploy** button is hidden by `.streamlit/config.toml` (`toolbarMode = "minimal"`).

### Roles

- **Student Portal**: after choosing Student, enter your name and roll number, answer each question, then submit. The tree input checks bracket balance as you type. Diagrams use an editable edge table.
- **Teacher Dashboard**:
  - **Create Exam**: create exams and add questions with a rubric builder for each type.
  - **Grade & Review**: click *Auto-Grade All Submissions*. Flagged answers show a yellow warning. You can override the final score.
  - **Analytics & Export**: see the average score, flagged count and pass rate. Use *Download Grades CSV* to export grades.

### Edge-list format
```
Raw Text -> Tokenizer : text
Tokenizer -> Stopword Filter : tokens
```
Chains are also accepted: `A -> B : x -> C : y`.

### Code test cases
`input_code` runs after the student's code. If it is an expression, its `repr()` is compared with `expected_output`; Python literals are compared by value, so `['#a','#b']` matches `['#a', '#b']`.

## Tests & benchmark

```powershell
.\venv\Scripts\python -m pytest
.\venv\Scripts\python tests\evaluate_accuracy.py            # built-in sample set
.\venv\Scripts\python tests\evaluate_accuracy.py --csv my_human_grades.csv
```

The built-in benchmark set is small and was graded by the developer. To measure real agreement with human grading, use a CSV of answers that a teacher graded independently. The CSV needs these columns: `question_type, reference_data, max_marks, student_response, human_score`.

## Security note

The code grader blocks dangerous imports and calls by inspecting the AST, then runs each test in an isolated `python -I` subprocess with a timeout. This protects against accidents and casual misuse. It is **not** a hardened sandbox. If students might be adversarial, run the app inside a container or VM.
