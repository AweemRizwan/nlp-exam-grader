# One-click setup for Windows 10/11 (CPU-only, ~1.5 GB total).
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CPU-only PyTorch FIRST (~200 MB) so sentence-transformers does not pull the 2.5 GB CUDA build.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Pre-download the NLI model (~550 MB) so the app works offline afterwards.
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/nli-deberta-v3-small', device='cpu')"

# Teacher password (only asked once; edit .streamlit\secrets.toml later to change it).
if (-not (Test-Path .streamlit\secrets.toml)) {
    do {
        $secure = Read-Host "Choose a teacher password" -AsSecureString
        $pw = [Runtime.InteropServices.Marshal]::PtrToStringAuto(
            [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
        $bad = [string]::IsNullOrWhiteSpace($pw) -or $pw.Contains("'")
        if ($bad) { Write-Host "Password must be non-empty and must not contain a single quote (')." -ForegroundColor Yellow }
    } while ($bad)
    New-Item -ItemType Directory -Force .streamlit | Out-Null
    # UTF-8 without BOM: a BOM breaks the TOML parser.
    [IO.File]::WriteAllText("$PSScriptRoot\.streamlit\secrets.toml", "teacher_password = '$pw'`n", (New-Object Text.UTF8Encoding $false))
    Write-Host "Teacher password saved to .streamlit\secrets.toml"
}
Write-Host "`nSetup complete. Start the app with:  .\venv\Scripts\streamlit run app.py" -ForegroundColor Green
