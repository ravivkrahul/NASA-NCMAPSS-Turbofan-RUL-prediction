# NASA N-CMAPSS Turbofan RUL Prediction



This repo predicts the remaining useful life (RUL, in flights) of simulated turbofan engines in NASA's N-CMAPSS dataset. It compares two tree models from Cohen, Huan & Ni (2023), both on the same 129 statistics per flight:

- **Model 1:** random forest (bagging: trees in parallel, averaged).
- **Model 2:** XGBoost (boosting: trees in sequence, each fixing the errors of the ones before).

## Setup



| | Windows | macOS / Linux |
|---|---|---|
| **Step 1, setup (once)** | `powershell -ExecutionPolicy Bypass -File setup_venv.ps1` | `bash setup_venv.sh` |
| **Step 2, run a script** | `.\.venv\Scripts\python.exe src/compare.py` | `.venv/bin/python src/compare.py` |

Step 1 creates `.venv`, installs the pinned `requirements.txt` and checks that every library imports. You need Python 3.12.

`.venv` is not in the repo, because a virtual environment only works on the computer it was made on.

## How to run

Run each script from the repo root, in this order. The first script needs the full dataset (see Data).

| Script | What it makes | Time |
|---|---|---|
| `src/utils.py` | `data/flight_features.csv` (129 statistics per flight) | ~2–10 min |
| `src/eda.py` | `fleet.png`, `health_params.png`, `same_flight.png`, `residuals.png` and the EDA numbers | ~8 min |
| `src/model_rf.py` | `pred_rf.csv`, `rf_checks.csv` (four seeds and an input check) | ~1 min |
| `src/model_xgb.py` | `pred_xgb.csv`, `xgb_checks.csv` (four seeds and an input check) | ~1 min |
| `src/compare.py` | `comparison.csv`, `predictions.png` | <1 min |

- **Outputs:** figures go to `outputs/figures/` and tables to `outputs/tables/`.
- **Order:** `compare.py` trains both models itself, so it only needs `data/flight_features.csv`.
- **Seeds:** all seeds are fixed, so the numbers reproduce.

## Data

- **Source:** NASA's N-CMAPSS dataset ("Turbofan Engine Degradation Simulation Data Set-2"), from the [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/). The dataset is described by Arias Chao, Kulkarni, Goebel & Fink (2020).
- **Licence:** a U.S. Government work from NASA; the Kaggle copy is labelled "U.S. Government Works".
- **Included:** no data. `data/` is empty in the repo, and `src/utils.py` builds the model data, `data/flight_features.csv` (129 statistics and the labels for each of the 6,825 flights), from the full dataset.
- **Download:** get the full dataset (about 29 GB of `.h5` files) from Kaggle: <https://www.kaggle.com/datasets/bishals098/nasa-cmapss-2-engine-degradation>. Put the files in `data/full/`, keeping their names, for example `data/full/N-CMAPSS_DS01-005.h5`.
  - DS08d is not used, because its file is truncated.
  - DS02 is used only in the EDA; the models leave it out, as Cohen et al. do.

