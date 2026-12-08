import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

SEED = 2026


def make_base_models():
    return {
        "xgb": XGBClassifier(
            n_estimators=420,
            max_depth=5,
            learning_rate=0.028,
            subsample=0.82,
            reg_lambda=2.10,
            eval_metric="logloss",
            random_state=SEED,
        ),
        "lgb": LGBMClassifier(
            n_estimators=380,
            num_leaves=31,
            learning_rate=0.032,
            colsample_bytree=0.78,
            reg_lambda=1.85,
            random_state=SEED,
            verbose=-1,
        ),
        "cat": CatBoostClassifier(
            iterations=450,
            depth=6,
            learning_rate=0.030,
            l2_leaf_reg=4.5,
            border_count=128,
            verbose=0,
            random_seed=SEED,
        ),
    }


def train_stacking(X_tr, y_tr, X_te, y_te, n_splits=5, tau=0.15):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    names = list(make_base_models())
    oof = np.zeros((len(X_tr), len(names)))  # Meta-features matrix Z (n x 3)
    z_te = np.zeros((len(X_te), len(names)))  # Test meta-features

    for tr_idx, va_idx in skf.split(X_tr, y_tr):
        models = make_base_models()
        for k, name in enumerate(names):
            m = models[name]
            m.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
            oof[va_idx, k] = m.predict_proba(X_tr.iloc[va_idx])[:, 1]
            z_te[:, k] += m.predict_proba(X_te)[:, 1] / n_splits

    # Level-1 Meta-learner trained strictly on Out-Of-Fold predictions
    meta = LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", max_iter=1000
    )
    meta.fit(oof, y_tr)
    p_te = meta.predict_proba(z_te)[:, 1]

    metrics = {
        "OOF_AUC": roc_auc_score(y_tr, meta.predict_proba(oof)[:, 1]),
        "TEST_AUC": roc_auc_score(y_te, p_te),
        "TEST_LOGLOSS": log_loss(y_te, p_te),
        "TEST_RECALL_TAU": recall_score(y_te, (p_te >= tau).astype(int)),
    }

    with mlflow.start_run(run_name="Stacking_Champion"):
        mlflow.log_params({"n_splits": n_splits, "tau": tau, "seed": SEED})
        mlflow.log_metrics(metrics)

    return meta, metrics
