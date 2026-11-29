"""Ensamble: mezcla lineal de distribuciones 1X2 (motor A, motor B, Elo).

    p_ens = w_A·p_A + w_B·p_B + w_Elo·p_Elo,   w ≥ 0,  Σw = 1

Una combinación convexa de distribuciones también es una distribución, así
que P(1)+P(X)+P(2)=1 se cumple por construcción. Los pesos se ajustan
minimizando el log-loss sobre las predicciones walk-forward (que ya están
fuera de muestra). Para medir el ensamble sin trampa, el backtest ajusta los
pesos con la primera mitad de las jornadas y lo evalúa en la segunda.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

MEMBERS = ["motor_a", "motor_b", "elo"]
DEFAULT = {m: 1 / len(MEMBERS) for m in MEMBERS}


def combine(probs: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    p = sum(weights[m] * np.asarray(probs[m], float) for m in MEMBERS)
    p = np.atleast_2d(p)
    return p / p.sum(axis=1, keepdims=True)


def fit_weights(probs: dict[str, np.ndarray], y, shrink: float = 0.2) -> dict[str, float]:
    """Pesos en el símplex (parametrización softmax) que minimizan el log-loss.

    shrink mezcla el resultado con pesos iguales: con pocas jornadas evita
    que un motor se lleve todo el peso por azar.
    """
    y = np.asarray(y, int)
    if len(y) < 30:
        return dict(DEFAULT)
    P = np.stack([np.asarray(probs[m], float) for m in MEMBERS])        # (k, n, 3)
    picked = P[:, np.arange(len(y)), y]                                   # (k, n)

    def nll(z):
        w = np.exp(z - z.max())
        w /= w.sum()
        return -np.mean(np.log(np.clip(w @ picked, 1e-12, None)))

    z = minimize(nll, np.zeros(len(MEMBERS)), method="Nelder-Mead", options={"maxiter": 2000}).x
    w = np.exp(z - z.max())
    w /= w.sum()
    w = (1 - shrink) * w + shrink / len(MEMBERS)
    return {m: round(float(v), 4) for m, v in zip(MEMBERS, w)}
