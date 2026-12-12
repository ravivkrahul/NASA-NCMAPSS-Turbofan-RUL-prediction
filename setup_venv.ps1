# Step 1 (Windows): create .venv and install the pinned libraries.
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File setup_venv.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Use the Python launcher if it is there, otherwise python on PATH
if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
if ($LASTEXITCODE -ne 0) { throw "Could not create .venv. Install Python 3.12 from python.org and try again." }

$venv = ".\.venv\Scripts\python.exe"
& $venv -m pip install --upgrade pip
& $venv -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed." }

# Check that every library imports
& $venv -c "import numpy, pandas, scipy, sklearn, xgboost, h5py, matplotlib; print('All libraries import.')"
if ($LASTEXITCODE -ne 0) { throw "A library does not import." }

Write-Host ""
Write-Host "Setup done. Step 2, run a script, for example:"
Write-Host "  .\.venv\Scripts\python.exe src/compare.py"
