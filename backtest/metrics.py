"""Métricas de pronósticos 1X2. Orden de clases: 0 = local, 1 = empate, 2 = visitante.

- log-loss:  -mean(log p[y])
- Brier:     mean(sum_k (p_k - o_k)^2)          (multiclase, entre 0 y 2)
- RPS:       mean(1/(r-1) * sum_i (P_i - O_i)^2)  con P, O acumuladas (r = 3)
             Penaliza menos un error "cercano" (empate en vez de local).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def _onehot(y, k=3):
    y = np.asarray(y, dtype=int)
    o = np.zeros((len(y), k))
    o[np.arange(len(y)), y] = 1.0
    return o


def check_probs(p, tol: float = 1e-6) -> np.ndarray:
    """Valida que cada fila sea una distribución: no negativa y suma 1."""
    p = np.asarray(p, dtype=float)
    if p.ndim == 1:
        p = p[None, :]
    if (p < -tol).any() or not np.allclose(p.sum(axis=1), 1.0, atol=tol):
        raise ValueError(f"probabilidades inválidas (sumas: {p.sum(axis=1)[:5]})")
    return p


def log_loss(p, y) -> float:
    p = check_probs(p)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(p)), np.asarray(y, int)], EPS, 1))))


def brier(p, y) -> float:
    p = check_probs(p)
    return float(np.mean(np.sum((p - _onehot(y, p.shape[1])) ** 2, axis=1)))


def rps(p, y) -> float:
    return float(np.mean(rps_each(p, y)))


def rps_each(p, y) -> np.ndarray:
    p = check_probs(p)
    cp, co = np.cumsum(p, axis=1), np.cumsum(_onehot(y, p.shape[1]), axis=1)
    return np.sum((cp - co)[:, :-1] ** 2, axis=1) / (p.shape[1] - 1)


def summary(p, y) -> dict:
    p = check_probs(p)
    y = np.asarray(y, int)
    return {"n": int(len(y)), "log_loss": round(log_loss(p, y), 4), "brier": round(brier(p, y), 4),
            "rps": round(rps(p, y), 4), "accuracy": round(float(np.mean(p.argmax(1) == y)), 4)}
