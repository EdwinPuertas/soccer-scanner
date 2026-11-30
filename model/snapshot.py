"""Instantánea de los modelos entrenados en el reentreno diario (4:00 a. m., Bogotá).

data/<liga>/model/
    meta.json            fecha del reentreno, partidos de entrenamiento, pesos, métricas
    dixon_coles.json     μ, γ, ρ, ataque y defensa por equipo (motor B)
    engine_a.txt         booster de LightGBM (motor A) en formato texto
    engine_a.pkl         respaldo si el motor A usa scikit-learn

Las corridas del resto del día cargan esta instantánea en vez de reentrenar;
el Elo y las features sí se actualizan con cada resultado nuevo.
"""
from __future__ import annotations

import json
import os
import pickle
from datetime import datetime, timezone

import numpy as np

from model.dixon_coles import DixonColes
from model.engine_a import EngineA


def model_dir(root: str, league: str) -> str:
    return os.path.join(root, "data", league, "model")


def save(root: str, league: str, dc: DixonColes, eng: EngineA, weights: dict, meta: dict) -> str:
    d = model_dir(root, league)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "dixon_coles.json"), "w", encoding="utf-8") as f:
        json.dump({"mu": dc.mu, "gamma": dc.gamma, "rho": dc.rho, "xi": dc.xi, "alpha": dc.alpha,
                   "n_train": dc.n_train, "att": dc.att, "def": dc.dfn}, f)
    for name in ("engine_a.txt", "engine_a.pkl"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            os.remove(p)
    kind = "prior"
    if eng.model is not None and hasattr(eng.model, "booster_"):
        eng.model.booster_.save_model(os.path.join(d, "engine_a.txt"))
        kind = "lightgbm"
    elif eng.model is not None:
        with open(os.path.join(d, "engine_a.pkl"), "wb") as f:
            pickle.dump(eng.model, f)
        kind = "pickle"
    meta = {**meta, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "engine_a_kind": kind, "engine_a_prior": list(map(float, eng.prior)),
            "engine_a_n_train": eng.n_train, "ensemble_weights": weights}
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return d


class _Booster:
    """Adaptador: Booster de LightGBM con la interfaz predict_proba."""

    def __init__(self, booster):
        self.booster = booster
        self.feature_importances_ = booster.feature_importance()

    def predict_proba(self, X):
        return np.asarray(self.booster.predict(X), float)


def load(root: str, league: str, max_age_h: float = 36.0):
    """Devuelve (dc, engine_a, weights, meta) o None si no hay instantánea reciente."""
    d = model_dir(root, league)
    mp = os.path.join(d, "meta.json")
    if not os.path.exists(mp):
        return None
    meta = json.load(open(mp, encoding="utf-8"))
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(meta["saved_at"])).total_seconds() / 3600
    if age > max_age_h:
        return None
    j = json.load(open(os.path.join(d, "dixon_coles.json"), encoding="utf-8"))
    dc = DixonColes(xi=j["xi"], alpha=j["alpha"])
    dc.mu, dc.gamma, dc.rho, dc.n_train = j["mu"], j["gamma"], j["rho"], j["n_train"]
    dc.att, dc.dfn = j["att"], j["def"]
    eng = EngineA()
    eng.prior = np.array(meta["engine_a_prior"])
    eng.n_train = meta["engine_a_n_train"]
    if meta["engine_a_kind"] == "lightgbm":
        import lightgbm as lgb
        eng.model = _Booster(lgb.Booster(model_file=os.path.join(d, "engine_a.txt")))
        eng.backend = "lightgbm"
    elif meta["engine_a_kind"] == "pickle":
        with open(os.path.join(d, "engine_a.pkl"), "rb") as f:
            eng.model = pickle.load(f)
    meta["age_h"] = round(age, 1)
    return dc, eng, meta["ensemble_weights"], meta
