"""Motor B: Poisson bivariado con corrección de Dixon-Coles y decaimiento temporal.

Ajuste en dos etapas (rápido y estable):
  1. log λ_local = μ + γ·(no neutral) + ataque_local + defensa_visitante
     log λ_visit = μ + ataque_visitante + defensa_local
     Regresión de Poisson con pesos w = exp(-ξ·días) y penalización L2 (alpha),
     que encoge a la media a los equipos con pocos partidos.
  2. ρ (dependencia en marcadores bajos) por máxima verosimilitud con λ fijos.

De la matriz de marcadores (0..10 × 0..10, renormalizada a 1) salen
1X2, más/menos de 2.5, ambos marcan y el marcador más probable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

MAXG = 10


def tau(x, y, lh, la, rho):
    t = np.ones_like(lh, dtype=float)
    t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


def score_matrix(lh: float, la: float, rho: float) -> np.ndarray:
    g = np.arange(MAXG + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    m[0, 0] *= 1 - lh * la * rho
    m[0, 1] *= 1 + lh * rho
    m[1, 0] *= 1 + la * rho
    m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum()


def markets(m: np.ndarray) -> dict:
    tot = np.add.outer(np.arange(MAXG + 1), np.arange(MAXG + 1))
    p1x2 = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
    p1x2 = p1x2 / p1x2.sum()
    i, j = np.unravel_index(np.argmax(m), m.shape)
    return {"p": p1x2, "over25": float(m[tot > 2.5].sum()), "btts": float(m[1:, 1:].sum()),
            "top_score": f"{i}-{j}", "top_score_p": float(m[i, j])}


class DixonColes:
    def __init__(self, xi: float = 0.0019, alpha: float = 0.002):
        self.xi, self.alpha = xi, alpha
        self.teams: dict[str, int] = {}
        self.mu = 0.0
        self.gamma = 0.25
        self.att: dict[str, float] = {}
        self.dfn: dict[str, float] = {}
        self.rho = 0.0
        self.n_train = 0

    def fit(self, df: pd.DataFrame, ref: pd.Timestamp | None = None) -> "DixonColes":
        df = df[df["valid_90"] == 1]
        if df.empty:
            return self
        ref = ref if ref is not None else df["date"].max()
        days = (ref - df["date"]).dt.total_seconds().to_numpy() / 86400.0
        w = np.exp(-self.xi * np.clip(days, 0, None))
        teams = sorted(set(df["home_id"]) | set(df["away_id"]))
        self.teams = {t: i for i, t in enumerate(teams)}
        n, T = len(df), len(teams)
        hi = df["home_id"].map(self.teams).to_numpy()
        ai = df["away_id"].map(self.teams).to_numpy()
        homef = (df["neutral"].to_numpy() == 0).astype(float)
        # columnas: [γ, ataque(T), defensa(T)]
        rows = np.arange(2 * n)
        att_idx = np.concatenate([hi, ai]) + 1
        def_idx = np.concatenate([ai, hi]) + 1 + T
        data_h = np.concatenate([homef, np.zeros(n)])
        X = sparse.csr_matrix(
            (np.concatenate([data_h, np.ones(2 * n), np.ones(2 * n)]),
             (np.concatenate([rows, rows, rows]), np.concatenate([np.zeros(2 * n, int), att_idx, def_idx]))),
            shape=(2 * n, 1 + 2 * T))
        y = np.concatenate([df["hg"].to_numpy(), df["ag"].to_numpy()]).astype(float)
        sw = np.concatenate([w, w])
        reg = PoissonRegressor(alpha=self.alpha, max_iter=400, tol=1e-6)
        reg.fit(X, y, sample_weight=sw / sw.mean())
        c = reg.coef_
        self.mu, self.gamma = float(reg.intercept_), float(c[0])
        a, d = c[1:1 + T], c[1 + T:]
        a, d = a - a.mean(), d - d.mean()   # identificabilidad: media cero
        self.mu += float(c[1:1 + T].mean() + c[1 + T:].mean())
        self.att = {t: float(a[i]) for t, i in self.teams.items()}
        self.dfn = {t: float(d[i]) for t, i in self.teams.items()}
        lh, la = self._lambdas(df)
        hg, ag = df["hg"].to_numpy(), df["ag"].to_numpy()

        def nll(r):
            t = tau(hg, ag, lh, la, r)
            return -np.sum(w * np.log(np.clip(t, 1e-10, None)))

        self.rho = float(minimize_scalar(nll, bounds=(-0.2, 0.2), method="bounded").x)
        self.n_train = n
        return self

    def params(self, home_id: str, away_id: str, neutral: int = 0) -> dict:
        return {"mu": self.mu, "gamma": self.gamma, "rho": self.rho, "neutral": int(neutral),
                "att_h": self.att.get(home_id, 0.0), "def_h": self.dfn.get(home_id, 0.0),
                "att_a": self.att.get(away_id, 0.0), "def_a": self.dfn.get(away_id, 0.0)}

    def _lambdas(self, df: pd.DataFrame):
        ah = df["home_id"].map(self.att).fillna(0.0).to_numpy()
        dh = df["home_id"].map(self.dfn).fillna(0.0).to_numpy()
        aa = df["away_id"].map(self.att).fillna(0.0).to_numpy()
        da = df["away_id"].map(self.dfn).fillna(0.0).to_numpy()
        homef = (df["neutral"].to_numpy() == 0).astype(float)
        lh = np.exp(self.mu + self.gamma * homef + ah + da)
        la = np.exp(self.mu + aa + dh)
        return lh, la

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
        lh, la = self._lambdas(df)
        probs, extra = [], []
        for x, y in zip(lh, la):
            mk = markets(score_matrix(float(x), float(y), self.rho))
            probs.append(mk.pop("p"))
            extra.append({"lambda_h": round(float(x), 3), "lambda_a": round(float(y), 3), **mk})
        return np.array(probs).reshape(-1, 3), extra
