"""Conector synthetic: partidos simulados con fuerzas conocidas (Poisson).

Sirve para tests, para correr todo sin red y para comprobar que los modelos
recuperan las fuerzas reales. El panel marca estos datos como simulados.
"""
from __future__ import annotations

import json
import math
import os
import random
from datetime import date, datetime, timedelta, timezone

from connectors.base import MATCH_FIELDS, Connector
from core.registry import CONNECTORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _poisson(rng: random.Random, lam: float) -> int:
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def teams_for(league: str, n: int = 12) -> list[dict]:
    rng = random.Random(f"teams-{league}")
    out = []
    for i in range(n):
        out.append({"id": f"{league}-{i}", "name": f"{league.split('.')[0].upper()} Equipo {i + 1:02d}",
                    "abbr": f"{league[:2].upper()}{i + 1:02d}",
                    "att": rng.gauss(0, 0.30), "def": rng.gauss(0, 0.25)})
    return out


def _row(league, eid, when: datetime, h, a, today: date, rng, home_adv=0.25, neutral=False) -> dict:
    r = {k: "" for k in MATCH_FIELDS}
    done = when.date() < today
    lh = math.exp(0.15 + (0 if neutral else home_adv) + h["att"] - a["def"])
    la = math.exp(0.15 + a["att"] - h["def"])
    r.update({"event_id": eid, "league": league, "season": when.year if when.month >= 7 else when.year - 1,
              "date_utc": when.strftime("%Y-%m-%dT%H:%MZ"), "state": "post" if done else "pre",
              "status_name": "STATUS_FULL_TIME" if done else "STATUS_SCHEDULED",
              "completed": int(done), "valid_90": int(done), "neutral": int(neutral),
              "home_id": h["id"], "home": h["name"], "home_abbr": h["abbr"],
              "away_id": a["id"], "away": a["name"], "away_abbr": a["abbr"], "summary_ok": int(done)})
    if done:
        r["hg"], r["ag"] = _poisson(rng, lh), _poisson(rng, la)
        r["h_sot"], r["a_sot"] = r["hg"] + _poisson(rng, 2.5), r["ag"] + _poisson(rng, 2.5)
        r["h_shots"], r["a_shots"] = r["h_sot"] + _poisson(rng, 6), r["a_sot"] + _poisson(rng, 6)
        p = min(70, max(30, round(50 + 20 * (h["att"] - a["att"]) + rng.gauss(0, 4), 1)))
        r["h_poss"], r["a_poss"] = p, round(100 - p, 1)
        r["h_formation"], r["a_formation"] = rng.choice(["4-3-3", "4-2-3-1", "3-5-2"]), rng.choice(["4-4-2", "4-3-3"])
    if rng.random() < 0.8:   # cuotas con 5 % de margen sobre la verdad + ruido
        ph = 0.0
        pd = pa = 0.0
        for i in range(11):
            for j in range(11):
                p = (math.exp(-lh) * lh ** i / math.factorial(i)) * (math.exp(-la) * la ** j / math.factorial(j))
                if i > j:
                    ph += p
                elif i == j:
                    pd += p
                else:
                    pa += p
        noise = [max(0.02, x * math.exp(rng.gauss(0, 0.05))) for x in (ph, pd, pa)]
        s = sum(noise)
        r["odds_home"], r["odds_draw"], r["odds_away"] = (round(1 / (x / s * 1.05), 3) for x in noise)
        r["odds_provider"] = "synthetic"
    return r


@CONNECTORS.register("synthetic", kind="matches", description="Partidos simulados (sin red)")
class Synthetic(Connector):
    kind = "matches"

    def fetch(self, league: str, history_days: int = 730, lookahead_days: int = 7,
              today: date | None = None, pool: list[str] | None = None, **kw) -> list[dict]:
        today = today or datetime.now(timezone.utc).date()
        rng = random.Random(f"matches-{league}-{today.isoformat()}")
        start = today - timedelta(days=history_days)
        rows = []
        if pool:   # copa: los 3 mejores de cada liga del pool, partidos entre semana
            teams = []
            for lg in pool:
                teams += sorted(teams_for(lg), key=lambda t: -(t["att"] + t["def"]))[:3]
            d, k = start, 0
            while d <= today + timedelta(days=lookahead_days):
                if d.weekday() == 2:
                    rng.shuffle(teams)
                    for i in range(0, len(teams) - 1, 2):
                        k += 1
                        rows.append(_row(league, f"{league}-{k}", datetime(d.year, d.month, d.day, 20),
                                         teams[i], teams[i + 1], today, rng))
                d += timedelta(days=1)
            return rows
        teams = teams_for(league)
        n = len(teams)
        rounds = []
        idx = list(range(n))
        for _ in range(n - 1):   # método del círculo
            rounds.append([(idx[i], idx[n - 1 - i]) for i in range(n // 2)])
            idx = [idx[0]] + [idx[-1]] + idx[1:-1]
        d, k, rnd = start - timedelta(days=start.weekday()) + timedelta(days=5), 0, 0
        while d <= today + timedelta(days=lookahead_days):
            pairs = rounds[rnd % len(rounds)]
            flip = (rnd // len(rounds)) % 2 == 1
            for (i, j) in pairs:
                h, a = (teams[j], teams[i]) if flip else (teams[i], teams[j])
                k += 1
                rows.append(_row(league, f"{league}-{k}", datetime(d.year, d.month, d.day, 15), h, a, today, rng))
            rnd += 1
            d += timedelta(days=7)
        return rows
