"""Validación walk-forward por jornada.

Jornada = semana calendario (lunes 00:00 UTC a domingo): en las ligas los
partidos de una fecha caen casi siempre en la misma semana y ESPN no publica
el número de jornada en todas las competiciones.

Para cada jornada J se entrena solo con partidos anteriores al lunes de J
(Elo previo, Dixon-Coles, motor A) y se predicen los partidos de J.
Se comparan: frecuencias (sin información), Elo, motor A, motor B y, si hay
cuotas, el mercado sin margen sobre el mismo subconjunto de partidos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.metrics import rps_each, summary
from market.odds import no_vig, valid_odds
from model.dixon_coles import DixonColes
from model.elo import EloBaseline
from model.engine_a import EngineA
from model.ensemble import MEMBERS, combine, fit_weights

MODELS = ["frecuencias", "elo", "motor_a", "motor_b"]


def week_start(ts: pd.Series) -> pd.Series:
    d = ts.dt.tz_convert("UTC").dt.normalize()
    return d - pd.to_timedelta(d.dt.weekday, unit="D")


def walk_forward(feat: pd.DataFrame, league: str, weeks: int = 30, dc_days: int = 730,
                 min_train: int = 200, xi: float = 0.0019, now: pd.Timestamp | None = None) -> dict:
    now = now or pd.Timestamp.now(tz="UTC")
    feat = feat.copy()
    feat["week"] = week_start(feat["date"])
    lg = feat[(feat["league"] == league) & (feat["res"] >= 0) & (feat["week"] < week_start(pd.Series([now]))[0])]
    all_weeks = sorted(lg["week"].unique())[-weeks:]
    recs, per_week = [], []
    for ws in all_weeks:
        train = feat[(feat["date"] < ws) & (feat["res"] >= 0)]
        test = lg[lg["week"] == ws]
        if len(train) < min_train or test.empty:
            continue
        freq = np.bincount(train["res"], minlength=3) / len(train)
        p_freq = np.tile(freq, (len(test), 1))
        p_elo = EloBaseline().fit(train.tail(4000)).predict(test)
        dc = DixonColes(xi=xi).fit(train[train["date"] >= ws - pd.Timedelta(days=dc_days)], ref=ws)
        p_b, _ = dc.predict(test)
        p_a = EngineA().fit(train).predict(test)
        for i, r in enumerate(test.itertuples(index=False)):
            mk = None
            if valid_odds(r.odds_home, r.odds_draw, r.odds_away):
                mk = no_vig([r.odds_home, r.odds_draw, r.odds_away])[0]
            recs.append({"event_id": r.event_id, "date": r.date.isoformat(), "week": ws.date().isoformat(),
                         "home": r.home, "away": r.away, "hg": int(r.hg), "ag": int(r.ag), "res": int(r.res),
                         "frecuencias": p_freq[i].tolist(), "elo": p_elo[i].tolist(),
                         "motor_a": p_a[i].tolist(), "motor_b": p_b[i].tolist(),
                         "mercado": [float(x) for x in mk] if mk is not None else None})
        per_week.append(ws.date().isoformat())
    return report(recs, league)


def report(recs: list[dict], league: str) -> dict:
    if not recs:
        return {"league": league, "n": 0, "metrics": {}, "vs_market": None, "weekly": [], "records": []}
    y = np.array([r["res"] for r in recs])
    metrics = {m: summary(np.array([r[m] for r in recs]), y) for m in MODELS}
    with_mkt = [r for r in recs if r["mercado"]]
    vs_market = None
    if len(with_mkt) >= 20:
        ym = np.array([r["res"] for r in with_mkt])
        vs_market = {m: summary(np.array([r[m] for r in with_mkt]), ym) for m in MODELS + ["mercado"]}
    # RPS acumulado por jornada
    weekly, acc = [], {m: [] for m in MODELS}
    for wk in sorted({r["week"] for r in recs}):
        rows = [r for r in recs if r["week"] == wk]
        yw = np.array([r["res"] for r in rows])
        point = {"week": wk, "n": len(rows)}
        for m in MODELS:
            acc[m].extend(rps_each(np.array([r[m] for r in rows]), yw).tolist())
            point[m] = round(float(np.mean(acc[m])), 4)
        weekly.append(point)
    agree = np.mean([np.argmax(r["motor_a"]) == np.argmax(r["motor_b"]) for r in recs])
    ens = ensemble_report(recs)
    return {"league": league, "n": len(recs), "weeks": len(weekly), "metrics": metrics, "ensemble": ens,
            "vs_market": vs_market, "n_market": len(with_mkt), "weekly": weekly,
            "engines_agree_pct": round(float(agree) * 100, 1),
            "records": [{**r, **{m: _round(r[m]) for m in MODELS}} for r in recs[-150:]]}


def _round(p, nd: int = 4) -> list[float]:
    r = [round(float(x), nd) for x in p]
    k = max(range(3), key=lambda i: r[i])
    r[k] = round(r[k] + (1.0 - sum(r)), nd)
    return r


def ensemble_report(recs: list[dict]) -> dict:
    """Pesos del ensamble (con todo el walk-forward, para producción) y su evaluación
    fuera de muestra: pesos de la 1.ª mitad de jornadas aplicados a la 2.ª mitad."""
    probs = lambda rows: {m: np.array([r[m] for r in rows]) for m in MEMBERS}
    y_all = np.array([r["res"] for r in recs])
    w_all = fit_weights(probs(recs), y_all)
    weeks = sorted({r["week"] for r in recs})
    half = weeks[len(weeks) // 2] if len(weeks) >= 4 else None
    out = {"weights": w_all, "weights_half": None, "n_oos": 0, "oos": None, "oos_market": None}
    if half is None:
        return out
    first = [r for r in recs if r["week"] < half]
    second = [r for r in recs if r["week"] >= half]
    w_half = fit_weights(probs(first), np.array([r["res"] for r in first]))
    p_ens = combine(probs(second), w_half)
    for r, p in zip(second, p_ens):
        r["ensamble"] = _round(p)
    y2 = np.array([r["res"] for r in second])
    oos = {m: summary(np.array([r[m] for r in second]), y2) for m in MODELS}
    oos["ensamble"] = summary(p_ens, y2)
    mk = [r for r in second if r["mercado"]]
    oos_m = None
    if len(mk) >= 20:
        ym = np.array([r["res"] for r in mk])
        oos_m = {m: summary(np.array([r[m] for r in mk]), ym) for m in ("motor_a", "motor_b", "elo", "ensamble", "mercado")}
    out.update(weights_half=w_half, n_oos=len(second), from_week=half, oos=oos, oos_market=oos_m)
    return out
