#!/usr/bin/env bash
# Step 1 (macOS/Linux): create .venv and install the pinned libraries.
# Run from the repo root:  bash setup_venv.sh
set -e
cd "$(dirname "$0")"

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# Check that every library imports
.venv/bin/python -c "import numpy, pandas, scipy, sklearn, xgboost, h5py, matplotlib; print('All libraries import.')"

echo ""
echo "Setup done. Step 2, run a script, for example:"
echo "  .venv/bin/python src/compare.py"
