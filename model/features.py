"""Features sin fuga para el motor A.

Regla central: toda feature de un partido usa solo partidos anteriores a su
fecha. Cada rolling se hace sobre la serie del equipo con shift(1) y el
"descanso" sale de la fecha del partido anterior.

Se construye un registro largo (una fila por equipo y partido, todas las
competiciones del pool) y luego se vuelve a unir como local/visitante.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROLL = ["pts", "gf", "ga", "sot_f", "sot_a", "xg_f", "xg_a", "shots_f", "shots_a"]
FEATURES = (
    ["elo_h", "elo_a", "elo_diff", "neutral"]
    + [f"{s}_{c}_{w}" for s in ("h", "a") for c in ROLL for w in (5, 10)]
    + ["h_rest", "a_rest", "rest_diff", "h_n", "a_n", "h_tbl_ppg", "a_tbl_ppg", "tbl_ppg_diff",
       "h_tbl_gd", "a_tbl_gd", "h_home_pts_10", "a_away_pts_10"]
)


def team_log(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (partido, equipo). Solo los campos necesarios."""
    base = ["event_id", "league", "season", "date", "valid_90", "neutral"]
    h = df[base].copy()
    h["team"], h["opp"], h["is_home"] = df["home_id"], df["away_id"], 1
    h["gf"], h["ga"] = df["hg"], df["ag"]
    h["sot_f"], h["sot_a"], h["xg_f"], h["xg_a"] = df["h_sot"], df["a_sot"], df["h_xg"], df["a_xg"]
    h["shots_f"], h["shots_a"] = df["h_shots"], df["a_shots"]
    a = df[base].copy()
    a["team"], a["opp"], a["is_home"] = df["away_id"], df["home_id"], 0
    a["gf"], a["ga"] = df["ag"], df["hg"]
    a["sot_f"], a["sot_a"], a["xg_f"], a["xg_a"] = df["a_sot"], df["h_sot"], df["a_xg"], df["h_xg"]
    a["shots_f"], a["shots_a"] = df["a_shots"], df["h_shots"]
    log = pd.concat([h, a], ignore_index=True)
    ok = log["valid_90"] == 1
    log.loc[~ok, ["gf", "ga", "sot_f", "sot_a", "xg_f", "xg_a", "shots_f", "shots_a"]] = np.nan
    log["pts"] = np.where(~ok, np.nan, np.where(log["gf"] > log["ga"], 3, np.where(log["gf"] == log["ga"], 1, 0)))
    return log.sort_values(["team", "date", "event_id"]).reset_index(drop=True)


def _roll(g: pd.Series, w: int) -> pd.Series:
    return g.shift(1).rolling(w, min_periods=1).mean()


def build_features(df: pd.DataFrame, table_league: str | None = None) -> pd.DataFrame:
    """df: partidos del pool con elo_h/elo_a ya calculados. Devuelve df + FEATURES."""
    log = team_log(df)
    g = log.groupby("team", sort=False)
    for c in ROLL:
        for w in (5, 10):
            log[f"{c}_{w}"] = g[c].transform(lambda s, w=w: _roll(s, w))
    log["rest"] = g["date"].diff().dt.total_seconds() / 86400.0
    log["n"] = g["pts"].transform(lambda s: s.shift(1).notna().cumsum())
    # forma específica: puntos como local (para el local) y como visitante (para el visitante)
    for flag, name in ((1, "home_pts_10"), (0, "away_pts_10")):
        sub = log[log["is_home"] == flag]
        log.loc[sub.index, name] = sub.groupby("team")["pts"].transform(lambda s: _roll(s, 10))
    # tabla: puntos y diferencia de gol por partido en la temporada y competición, antes del partido
    gt = log.groupby(["team", "league", "season"], sort=False)
    log["tbl_ppg"] = gt["pts"].transform(lambda s: s.shift(1).expanding().mean())
    log["gd"] = log["gf"] - log["ga"]
    log["tbl_gd"] = gt["gd"].transform(lambda s: s.shift(1).expanding().mean())

    keep = [f"{c}_{w}" for c in ROLL for w in (5, 10)] + ["rest", "n", "tbl_ppg", "tbl_gd",
                                                           "home_pts_10", "away_pts_10"]
    hs = log[log["is_home"] == 1].set_index("event_id")[keep].add_prefix("h_")
    as_ = log[log["is_home"] == 0].set_index("event_id")[keep].add_prefix("a_")
    out = df.join(hs, on="event_id").join(as_, on="event_id")
    out["elo_diff"] = out["elo_h"] - out["elo_a"]
    out["rest_diff"] = out["h_rest"].clip(upper=14) - out["a_rest"].clip(upper=14)
    out["tbl_ppg_diff"] = out["h_tbl_ppg"] - out["a_tbl_ppg"]
    out["h_rest"], out["a_rest"] = out["h_rest"].clip(upper=30), out["a_rest"].clip(upper=30)
    out["h_n"], out["a_n"] = out["h_n"].fillna(0), out["a_n"].fillna(0)
    return out


def team_profiles(log_df: pd.DataFrame, ratings: dict, dc) -> dict:
    """Resumen por equipo para el análisis táctico comparativo del panel."""
    log = team_log(log_df)
    log = log[log["valid_90"] == 1]
    prof = {}
    for team, g in log.groupby("team"):
        last = g.tail(10)
        prof[team] = {
            "elo": round(ratings.get(team, 1500.0), 1),
            "att": round(dc.att.get(team, 0.0), 3) if dc else None,
            "def": round(dc.dfn.get(team, 0.0), 3) if dc else None,
            "n": int(len(g)),
            "gf10": _r(last["gf"].mean()), "ga10": _r(last["ga"].mean()),
            "sot10": _r(last["sot_f"].mean()), "sota10": _r(last["sot_a"].mean()),
            "shots10": _r(last["shots_f"].mean()),
            "xg10": _r(last["xg_f"].mean()), "pts10": _r(last["pts"].mean()),
            "form": "".join({3: "G", 1: "E", 0: "P"}[int(p)] for p in g["pts"].tail(5)),
        }
    return prof


def _r(x, nd=2):
    return None if x is None or x != x else round(float(x), nd)
