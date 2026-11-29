"""Elo con ventaja de local y multiplicador por diferencia de goles (estilo World Football Elo).

- Se recorre el historial en orden; cada partido guarda el Elo *previo* (sin fuga).
- Los IDs de ESPN son globales, así que un mismo Elo cubre liga y copa.
- La línea base 1X2 es un logit ordenado sobre x = (Elo_local + H - Elo_visitante)/400,
  ajustado solo con partidos de entrenamiento. Por construcción P(L)+P(E)+P(V) = 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

START = 1500.0


def gd_mult(gd: int) -> float:
    gd = abs(int(gd))
    return 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8


def run_elo(df: pd.DataFrame, k: float = 20.0, home: float = 60.0) -> tuple[pd.DataFrame, dict]:
    """Devuelve (df con elo_h, elo_a previos, ratings actuales)."""
    r: dict[str, float] = {}
    eh, ea = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for i, row in enumerate(df.itertuples(index=False)):
        h, a = row.home_id, row.away_id
        rh, ra = r.get(h, START), r.get(a, START)
        eh[i], ea[i] = rh, ra
        if row.valid_90 != 1 or row.hg != row.hg:   # sin resultado a 90'
            continue
        adv = 0.0 if row.neutral else home
        exp_h = 1.0 / (1.0 + 10 ** (-(rh + adv - ra) / 400))
        s = 1.0 if row.hg > row.ag else 0.5 if row.hg == row.ag else 0.0
        delta = k * gd_mult(row.hg - row.ag) * (s - exp_h)
        r[h], r[a] = rh + delta, ra - delta
    out = df.copy()
    out["elo_h"], out["elo_a"] = eh, ea
    return out, r


def elo_x(df: pd.DataFrame, home: float = 60.0) -> np.ndarray:
    return ((df["elo_h"] + np.where(df["neutral"] == 1, 0.0, home) - df["elo_a"]) / 400.0).to_numpy()


class EloBaseline:
    """Logit ordenado: P(V) = σ(c1 - βx), P(V o E) = σ(c2 - βx), c2 > c1."""

    def __init__(self, home: float = 60.0):
        self.home = home
        self.params = np.array([2.0, -0.6, 0.6])

    def fit(self, df: pd.DataFrame) -> "EloBaseline":
        x, y = elo_x(df, self.home), df["res"].to_numpy()

        def nll(t):
            p = self._probs(x, t)
            return -np.sum(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)))

        if len(y) >= 30:
            res = minimize(nll, self.params, method="Nelder-Mead", options={"maxiter": 2000})
            self.params = res.x
        return self

    @staticmethod
    def _probs(x, t):
        b, c1, gap = t[0], t[1], abs(t[2] - t[1])
        pa = expit(c1 - b * x)
        pad = expit(c1 + gap - b * x)
        p = np.column_stack([1 - pad, pad - pa, pa])
        p = np.clip(p, 1e-9, 1)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._probs(elo_x(df, self.home), self.params)
