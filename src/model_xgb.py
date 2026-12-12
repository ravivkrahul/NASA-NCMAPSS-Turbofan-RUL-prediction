"""Model 2: flight statistics + XGBoost (Cohen, Huan & Ni, 2023).

Boosting: 100 shallow trees are built one after another, each one correcting the errors of the trees before it.

    python src/model_xgb.py

Writes outputs/tables/pred_xgb.csv (test predictions, seed 0) and outputs/tables/xgb_checks.csv.
"""
from xgboost import XGBRegressor

from utils import run_model


def make_model(seed):
    # settings from Cohen et al.: 100 rounds, learning rate 0.3, depth 6
    return XGBRegressor(n_estimators=100, learning_rate=0.3, max_depth=6, tree_method="hist",
                        n_jobs=-1, random_state=seed)


if __name__ == "__main__":
    run_model("xgb", make_model, paper_rmse="9.97 +/- 0.05")
