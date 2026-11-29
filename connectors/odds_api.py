"""Conector odds_api: cuotas 1X2 (y opcionalmente totales) de The Odds API.

Requiere ODDS_API_KEY. Cada llamada a /odds gasta créditos: 1 por mercado y
por región. Por defecto solo h2h y región eu (variable ODDS_MARKETS para
agregar totals). Devuelve el consenso: promedio entre casas de la cuota
decimal de cada resultado, más la mejor cuota disponible.

Los partidos se emparejan con los de ESPN por nombre normalizado de los
equipos y fecha (±1 día).
"""
from __future__ import annotations

import os
import re
import unicodedata
import urllib.parse
from datetime import datetime, timedelta

from connectors.base import Connector, get_json
from core.registry import CONNECTORS

BASE = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
STOP = {"fc", "cf", "sc", "ac", "afc", "cd", "ca", "club", "de", "la", "el", "the", "sv", "vfb", "vfl",
        "fk", "us", "as", "ss", "rc", "rcd", "real", "deportivo", "atletico", "1", "04", "05", "1899", "1846",
        "1909", "1907", "united", "city"}
ALIAS = {"man": "manchester", "utd": "united", "spurs": "tottenham", "wolves": "wolverhampton",
         "inter": "internazionale", "psg": "paris", "bayern": "bayern", "gladbach": "monchengladbach"}


def norm_tokens(name: str) -> set[str]:
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    toks = re.findall(r"[a-z0-9]+", s)
    toks = [ALIAS.get(t, t) for t in toks]
    keep = {t for t in toks if t not in STOP and len(t) > 1}
    return keep or set(toks)


def same_team(a: str, b: str) -> float:
    ta, tb = norm_tokens(a), norm_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def match_event(odds_ev: dict, matches: list[dict]) -> dict | None:
    try:
        t = datetime.fromisoformat(odds_ev["commence_time"].replace("Z", "+00:00"))
    except Exception:
        return None
    best, score = None, 0.0
    for m in matches:
        try:
            tm = datetime.fromisoformat(str(m["date_utc"]).replace("Z", "+00:00"))
        except Exception:
            continue
        if abs(tm - t) > timedelta(days=1):
            continue
        s = same_team(odds_ev["home_team"], m["home"]) + same_team(odds_ev["away_team"], m["away"])
        if s > score:
            best, score = m, s
    return best if score >= 1.0 else None


def consensus(odds_ev: dict) -> dict:
    """Promedio de la cuota decimal entre casas y mejor cuota, por resultado."""
    home, away = odds_ev["home_team"], odds_ev["away_team"]
    acc = {"home": [], "draw": [], "away": [], "over": [], "under": []}
    for bk in odds_ev.get("bookmakers", []):
        for mk in bk.get("markets", []):
            if mk["key"] == "h2h":
                for o in mk["outcomes"]:
                    k = "home" if o["name"] == home else "away" if o["name"] == away else "draw"
                    acc[k].append(float(o["price"]))
            elif mk["key"] == "totals":
                for o in mk["outcomes"]:
                    if abs(float(o.get("point", 0)) - 2.5) < 1e-9:
                        acc["over" if o["name"].lower() == "over" else "under"].append(float(o["price"]))
    out = {"books": len(odds_ev.get("bookmakers", []))}
    for k, v in acc.items():
        if v:
            out[k] = round(sum(v) / len(v), 4)
            out[f"best_{k}"] = max(v)
    return out


@CONNECTORS.register("odds_api", kind="odds", description="Cuotas 1X2 en vivo (The Odds API)")
class OddsApi(Connector):
    kind = "odds"
    requires_env = ["ODDS_API_KEY"]

    def __init__(self, getter=get_json, **options):
        super().__init__(**options)
        self.get = getter

    def fetch(self, sport: str, matches: list[dict], **kw) -> dict[str, dict]:
        """Devuelve {event_id_espn: {home, draw, away, [over, under], books, ...}}."""
        if not sport:
            return {}
        params = {"apiKey": os.environ["ODDS_API_KEY"], "regions": os.environ.get("ODDS_REGIONS", "eu"),
                  "markets": os.environ.get("ODDS_MARKETS", "h2h"), "oddsFormat": "decimal"}
        data = self.get(BASE.format(sport=sport) + "?" + urllib.parse.urlencode(params))
        out, unmatched = {}, 0
        for ev in data or []:
            m = match_event(ev, matches)
            if not m:
                unmatched += 1
                continue
            c = consensus(ev)
            if all(k in c for k in ("home", "draw", "away")):
                c["provider"] = "the-odds-api"
                out[m["event_id"]] = c
        self.last_fetch_stats = {"events": len(data or []), "matched": len(out), "unmatched": unmatched}
        return out
