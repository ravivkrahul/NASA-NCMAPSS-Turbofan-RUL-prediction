"""Model 1: flight statistics + random forest (Cohen, Huan & Ni, 2023).

Bagging: 100 deep trees are each trained on a random resample of the flights, and their predictions are averaged.

    python src/model_rf.py

Writes outputs/tables/pred_rf.csv (test predictions, seed 0) and outputs/tables/rf_checks.csv.
"""
from sklearn.ensemble import RandomForestRegressor

from utils import run_model


def make_model(seed):
    # settings from Cohen et al.: 100 trees, otherwise scikit-learn defaults
    return RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=seed)


if __name__ == "__main__":
    run_model("rf", make_model, paper_rmse="10.30 +/- 0.07")
