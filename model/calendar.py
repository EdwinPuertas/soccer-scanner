"""Contexto de calendario de cada equipo alrededor de un partido.

Usa todos los cachés (data/*/matches.csv): como los IDs de ESPN son
globales, un equipo de LaLiga aparece también en la Champions.

- prev_h / next_h: horas desde el partido anterior y hasta el siguiente (cualquier competición).
- other_comp: nombre de otra competición jugada a ±days días (rotación probable).
- travel: viaje internacional (visitante en copa continental, o venía de jugar
  de visitante en una copa continental hace <= 4 días). Aproximación: no hay
  coordenadas de las sedes.
"""
from __future__ import annotations

import pandas as pd

DEAD = {"STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED"}


class Calendar:
    def __init__(self, all_matches: pd.DataFrame, names: dict[str, str], continental: set[str]):
        df = all_matches[~all_matches["status_name"].isin(DEAD)]
        h = df[["event_id", "league", "date", "home_id"]].rename(columns={"home_id": "team"}).assign(away=0)
        a = df[["event_id", "league", "date", "away_id"]].rename(columns={"away_id": "team"}).assign(away=1)
        self.log = pd.concat([h, a]).sort_values("date")
        self.by_team = {t: g for t, g in self.log.groupby("team")}
        self.names, self.continental = names, continental

    def team(self, team: str, event_id: str, when: pd.Timestamp, league: str, is_away: bool, days: int = 3) -> dict:
        g = self.by_team.get(team)
        out = {"prev_h": None, "next_h": None, "other_comp": None, "travel": None}
        if g is None:
            return out
        g = g[g["event_id"] != event_id]
        prev, nxt = g[g["date"] < when], g[g["date"] > when]
        if len(prev):
            out["prev_h"] = round((when - prev["date"].iloc[-1]).total_seconds() / 3600, 1)
        if len(nxt):
            out["next_h"] = round((nxt["date"].iloc[0] - when).total_seconds() / 3600, 1)
        near = g[(g["league"] != league) & ((g["date"] - when).abs() <= pd.Timedelta(days=days))]
        if len(near):
            r = near.iloc[0]
            delta = (r["date"] - when).total_seconds() / 86400
            out["other_comp"] = f"{self.names.get(r['league'], r['league'])} ({'+' if delta > 0 else ''}{delta:.0f} d)"
        if is_away and league in self.continental:
            out["travel"] = "visitante en copa continental"
        elif len(prev):
            p = prev.iloc[-1]
            if p["league"] in self.continental and p["away"] == 1 and (when - p["date"]) <= pd.Timedelta(days=4):
                out["travel"] = "vuelve de jugar de visitante en copa continental"
        return out
