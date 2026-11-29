"""Conector espn: calendario, resultados y estadísticas de la API pública de ESPN (sin key).

- Calendario: site.api.espn.com/apis/site/v2/sports/soccer/<liga>/scoreboard?dates=YYYYMMDD
- Resumen:    site.api.espn.com/apis/site/v2/sports/soccer/<liga>/summary?event=<id>

Descargas en paralelo (ThreadPoolExecutor): primero un scoreboard por fecha y
después un summary por partido terminado al que le falten estadísticas.

Caché incremental por liga en data/<liga>/:
    matches.csv    un partido por fila (columnas en connectors.base.MATCH_FIELDS)
    scanned.json   fechas cerradas (todos sus partidos terminaron hace >= 3 días):
                   no se vuelven a pedir.
"""
from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

from connectors.base import MATCH_FIELDS, Connector, get_json
from core.registry import CONNECTORS

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}"
SCOREBOARD = BASE + "/scoreboard?dates={day}&limit=200"
SUMMARY = BASE + "/summary?event={event}"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

# Estados en que el resultado a 90' no se conoce desde el marcador final
NOT_90 = {"STATUS_FINAL_AET", "STATUS_FINAL_PEN", "STATUS_END_OF_EXTRATIME", "STATUS_SHOOTOUT",
          "STATUS_FINAL_ET", "STATUS_ABANDONED"}
DEAD = {"STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED", "STATUS_FORFEIT"}

# nombres de estadística de ESPN -> columna
STAT_KEYS = {"totalShots": "shots", "shotsOnTarget": "sot", "possessionPct": "poss",
             "expectedGoals": "xg", "xG": "xg"}   # ESPN no publica xG en estas ligas (probe 2026-11-29)


def league_dir(league: str) -> str:
    return os.path.join(DATA, league)


def _num(v):
    try:
        return float(str(v).replace("%", "").strip())
    except (TypeError, ValueError):
        return ""


def american_to_decimal(ml):
    try:
        ml = float(str(ml).replace("+", ""))
    except (TypeError, ValueError):
        return ""
    if ml == 0:
        return ""
    return round(1 + ml / 100, 4) if ml > 0 else round(1 + 100 / abs(ml), 4)


def _ml(v):
    """Moneyline americana desde un número, un texto '+125' o un dict {moneyLine|odds|close|open}."""
    if isinstance(v, dict):
        for k in ("moneyLine", "odds"):
            if v.get(k) not in (None, ""):
                return v[k]
        for k in ("close", "open"):
            if isinstance(v.get(k), dict):
                return _ml(v[k])
        return None
    return v


def _triplet(h, d, a, provider) -> dict:
    h, d, a = american_to_decimal(_ml(h)), american_to_decimal(_ml(d)), american_to_decimal(_ml(a))
    if h and d and a:
        return {"odds_home": h, "odds_draw": d, "odds_away": a, "odds_provider": f"espn:{provider}"}
    return {}


def _odds(comp: dict) -> dict:
    """Cuotas 1X2 que ESPN publica (DraftKings, moneylines americanas), si existen.

    Scoreboard (partido por jugar): odds[i].moneyline.{home,away,draw}.close.odds
    Summary (también partidos ya jugados): pickcenter[i].{homeTeamOdds,awayTeamOdds}.moneyLine, drawOdds
    """
    for o in comp.get("odds") or comp.get("pickcenter") or []:
        if not isinstance(o, dict):          # en partidos terminados ESPN manda [null]
            continue
        prov = str((o.get("provider") or {}).get("name", "?"))
        ml = o.get("moneyline") or {}
        got = _triplet(ml.get("home"), ml.get("draw"), ml.get("away"), prov)
        if not got:
            got = _triplet(o.get("homeTeamOdds"), o.get("drawOdds"), o.get("awayTeamOdds"), prov)
        if got:
            return got
    return {}


def parse_event(ev: dict, league: str) -> dict | None:
    comp = (ev.get("competitions") or [{}])[0]
    side = {c.get("homeAway"): c for c in comp.get("competitors", [])}
    if "home" not in side or "away" not in side:
        return None
    st = (ev.get("status") or comp.get("status") or {}).get("type") or {}
    name = st.get("name", "")
    completed = bool(st.get("completed")) and name not in DEAD
    venue = comp.get("venue") or {}
    addr = venue.get("address") or {}
    row = {k: "" for k in MATCH_FIELDS}
    row.update({
        "event_id": str(ev["id"]), "league": league,
        "season": (ev.get("season") or {}).get("year", ""),
        "date_utc": ev.get("date", ""), "state": st.get("state", ""), "status_name": name,
        "completed": int(completed), "valid_90": int(completed and name not in NOT_90),
        "venue": venue.get("fullName", ""), "city": addr.get("city", ""), "country": addr.get("country", ""),
        "neutral": int(bool(comp.get("neutralSite"))), "summary_ok": 0,
    })
    for key, pre in (("home", "h"), ("away", "a")):
        c = side[key]
        t = c.get("team") or {}
        row[f"{key}_id"] = str(t.get("id", c.get("id", "")))
        row[key] = t.get("displayName") or t.get("name") or ""
        row[f"{key}_abbr"] = t.get("abbreviation", "")
        if completed:
            row["hg" if key == "home" else "ag"] = int(_num(c.get("score")) or 0)
        if completed:   # antes del partido ESPN manda las estadísticas en 0
            for s in c.get("statistics") or []:
                col = STAT_KEYS.get(s.get("name"))
                if col:
                    row[f"{pre}_{col}"] = _num(s.get("displayValue", s.get("value")))
    row.update(_odds(comp))
    return row


def parse_scoreboard(sb: dict, league: str) -> list[dict]:
    out = []
    for ev in sb.get("events", []) or []:
        r = parse_event(ev, league)
        if r:
            out.append(r)
    return out


def parse_summary(sm: dict, row: dict) -> dict:
    """Completa tiros, tiros al arco, posesión, xG (si ESPN lo da) y formación."""
    row = dict(row)
    pre = {row["home_id"]: "h", row["away_id"]: "a"}
    for t in (sm.get("boxscore") or {}).get("teams", []) or []:
        p = pre.get(str((t.get("team") or {}).get("id")))
        if not p:
            continue
        for s in t.get("statistics") or []:
            col = STAT_KEYS.get(s.get("name"))
            if col:
                row[f"{p}_{col}"] = _num(s.get("displayValue", s.get("value")))
    for r in sm.get("rosters", []) or []:
        p = pre.get(str((r.get("team") or {}).get("id")))
        if p and r.get("formation"):
            row[f"{p}_formation"] = r["formation"]
    if not row.get("odds_home"):
        row.update(_odds({"pickcenter": sm.get("pickcenter")}))
    row["summary_ok"] = 1
    return row


def read_cache(league: str) -> dict[str, dict]:
    path = os.path.join(league_dir(league), "matches.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["event_id"]: r for r in csv.DictReader(f)}


def write_cache(league: str, rows: dict[str, dict]) -> str:
    os.makedirs(league_dir(league), exist_ok=True)
    path = os.path.join(league_dir(league), "matches.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MATCH_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: (r["date_utc"], r["event_id"])):
            w.writerow(r)
    return path


@CONNECTORS.register("espn", kind="matches", description="Calendario, resultados y estadísticas (ESPN, sin key)")
class Espn(Connector):
    kind = "matches"

    def __init__(self, getter=get_json, **options):
        super().__init__(**options)
        self.get = getter   # inyectable para tests

    def fetch(self, league: str, history_days: int = 730, lookahead_days: int = 7, workers: int = 12,
              max_summaries: int = 900, today: date | None = None, **kw) -> list[dict]:
        today = today or datetime.now(timezone.utc).date()
        cache = read_cache(league)
        scanned_path = os.path.join(league_dir(league), "scanned.json")
        scanned = json.load(open(scanned_path)) if os.path.exists(scanned_path) else {}
        days = [today + timedelta(days=i) for i in range(-history_days, lookahead_days + 1)]
        todo = [d for d in days if d.strftime("%Y%m%d") not in scanned]
        stats = {"dates_total": len(days), "dates_fetched": 0, "dates_cached": len(days) - len(todo),
                 "events_new": 0, "events_updated": 0, "summaries": 0, "errors": []}

        def one_day(d: date):
            return d, parse_scoreboard(self.get(SCOREBOARD.format(league=league, day=d.strftime("%Y%m%d"))), league)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(one_day, d) for d in todo]
            for fut in as_completed(futs):
                try:
                    d, rows = fut.result()
                except Exception as exc:
                    stats["errors"].append(f"scoreboard: {type(exc).__name__}: {str(exc)[:80]}")
                    continue
                stats["dates_fetched"] += 1
                for r in rows:
                    old = cache.get(r["event_id"])
                    if old is None:
                        stats["events_new"] += 1
                    else:
                        stats["events_updated"] += 1
                        # conserva lo que vino del summary
                        for k in ("h_shots", "a_shots", "h_sot", "a_sot", "h_poss", "a_poss", "h_xg", "a_xg",
                                  "h_formation", "a_formation", "summary_ok"):
                            if old.get(k) not in ("", None) and r.get(k) in ("", None, 0):
                                r[k] = old[k]
                        for k in ("odds_home", "odds_draw", "odds_away", "odds_provider"):
                            if old.get(k) and not r.get(k):
                                r[k] = old[k]   # cuota previa al partido
                    cache[r["event_id"]] = r
                closed = (today - d).days >= 3 and all(str(r["completed"]) == "1" or r["status_name"] in DEAD
                                                      for r in rows)
                if closed:
                    scanned[d.strftime("%Y%m%d")] = len(rows)

        need = [r for r in cache.values() if str(r["completed"]) == "1" and str(r.get("summary_ok")) != "1"]
        need = sorted(need, key=lambda r: r["date_utc"], reverse=True)[:max_summaries]

        def one_summary(r: dict):
            return parse_summary(self.get(SUMMARY.format(league=league, event=r["event_id"])), r)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(one_summary, r) for r in need]
            for fut in as_completed(futs):
                try:
                    r = fut.result()
                except Exception as exc:
                    stats["errors"].append(f"summary: {type(exc).__name__}: {str(exc)[:80]}")
                    continue
                cache[r["event_id"]] = r
                stats["summaries"] += 1

        write_cache(league, cache)
        os.makedirs(league_dir(league), exist_ok=True)
        with open(scanned_path, "w") as f:
            json.dump(dict(sorted(scanned.items())), f, indent=0)
        stats["errors"] = stats["errors"][:20]
        self.last_fetch_stats = stats
        return list(cache.values())


@CONNECTORS.register("csv_cache", kind="matches", description="Solo el caché data/<liga>/matches.csv")
class CsvCache(Connector):
    kind = "matches"

    def fetch(self, league: str, **kw) -> list[dict]:
        rows = list(read_cache(league).values())
        if not rows:
            raise RuntimeError(f"no hay caché en data/{league}/matches.csv")
        return rows
