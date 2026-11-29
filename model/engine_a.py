"""Motor A: gradient boosting multiclase (LightGBM; respaldo: HistGradientBoosting de scikit-learn).

Entrena con las features sin fuga de model.features sobre partidos del pool
anteriores al corte. predict() devuelve filas que suman 1 (softmax del
modelo, renormalizado por seguridad numérica).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from model.features import FEATURES

try:
    import lightgbm as lgb
    BACKEND = "lightgbm"
except Exception:  # pragma: no cover
    lgb = None
    BACKEND = "sklearn-hgb"


class EngineA:
    def __init__(self, seed: int = 7):
        self.seed = seed
        self.model = None
        self.backend = BACKEND
        self.prior = np.array([0.45, 0.27, 0.28])
        self.n_train = 0

    def fit(self, feat: pd.DataFrame) -> "EngineA":
        tr = feat[(feat["res"] >= 0) & feat["elo_h"].notna()]
        self.n_train = len(tr)
        if len(tr) < 150:
            self.prior = np.bincount(tr["res"], minlength=3) / max(len(tr), 1) if len(tr) else self.prior
            self.model = None
            return self
        X, y = tr[FEATURES].astype(float), tr["res"].astype(int)
        if lgb is not None:
            self.model = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.01,
                num_leaves=5, min_child_samples=min(100, max(20, len(tr) // 30)), subsample=0.8,
                subsample_freq=1, colsample_bytree=0.5, reg_lambda=10.0, random_state=self.seed, verbose=-1)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier
            self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.01, max_leaf_nodes=5,
                                                        min_samples_leaf=100, l2_regularization=10.0,
                                                        random_state=self.seed)
        self.model.fit(X, y)
        return self

    def predict(self, feat: pd.DataFrame) -> np.ndarray:
        if self.model is None or len(feat) == 0:
            p = np.tile(self.prior, (len(feat), 1))
        else:
            p = self.model.predict_proba(feat[FEATURES].astype(float))
        p = np.clip(np.asarray(p, float), 1e-9, 1)
        return p / p.sum(axis=1, keepdims=True)

    def importances(self, top: int = 10) -> list[dict]:
        if self.model is None or not hasattr(self.model, "feature_importances_"):
            return []
        imp = np.asarray(self.model.feature_importances_, float)
        imp = imp / imp.sum() if imp.sum() else imp
        order = np.argsort(-imp)[:top]
        return [{"feature": FEATURES[i], "importance": round(float(imp[i]), 4)} for i in order]
