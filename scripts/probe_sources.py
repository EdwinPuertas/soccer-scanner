"""Prueba cada fuente desde GitHub Actions y guarda el reporte y muestras reales.

Escribe:
    probe/report.md / probe/report.json      código HTTP, bytes y notas por fuente
    tests/fixtures/espn/*.json               muestras reales de ESPN para los tests

Solo librería estándar. Las fuentes con key se prueban si el secreto existe.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tests", "fixtures", "espn")
OUT = os.path.join(ROOT, "probe")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/{}"
LEAGUES = [l["code"] for l in json.load(open(os.path.join(ROOT, "config", "leagues.json")))["leagues"]]

rows: list[dict] = []


def get(url: str, headers: dict | None = None, timeout: int = 25):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json", **(headers or {})})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, body, round(time.time() - t0, 2), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read() or b"", round(time.time() - t0, 2), dict(e.headers or {})
    except Exception as e:  # timeout, DNS…
        return f"ERR {type(e).__name__}", str(e).encode(), round(time.time() - t0, 2), {}


def probe(source: str, url: str, headers: dict | None = None, note: str = "", hide: str | None = None):
    code, body, secs, hdr = get(url, headers)
    shown = url.replace(hide, "***") if hide else url
    rows.append({"source": source, "code": code, "bytes": len(body), "secs": secs, "url": shown, "note": note})
    print(f"{code} {len(body):>8} {secs:>5}s {source:<16} {shown}")
    try:
        return code, json.loads(body.decode("utf-8")), hdr
    except Exception:
        return code, None, hdr


def save(name: str, obj) -> None:
    os.makedirs(FIX, exist_ok=True)
    with open(os.path.join(FIX, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def espn_structure(sb: dict) -> str:
    """Resume qué campos trae un scoreboard (para decidir qué parsear)."""
    ev = (sb or {}).get("events") or []
    if not ev:
        return "sin eventos"
    comp = (ev[0].get("competitions") or [{}])[0]
    c0 = (comp.get("competitors") or [{}])[0]
    stats = sorted({s.get("name") for c in comp.get("competitors", []) for s in c.get("statistics", [])})
    return (f"{len(ev)} eventos; competitor keys={sorted(c0.keys())}; stats={stats}; "
            f"odds={'sí' if comp.get('odds') else 'no'}; venue={'sí' if comp.get('venue') else 'no'}; "
            f"season={ev[0].get('season')}")


def main() -> int:
    today = datetime.now(timezone.utc).date()
    d = lambda x: x.strftime("%Y%m%d")
    past, future = today - timedelta(days=14), today + timedelta(days=7)

    # ---------------- ESPN
    # rangos de fechas: ¿qué forma acepta ESPN? (en la primera prueba el rango con &limit dio 400)
    probe("espn", ESPN.format(f"eng.1/scoreboard?dates={d(past)}-{d(today)}"), note="rango sin limit")
    probe("espn", ESPN.format(f"eng.1/scoreboard?dates={d(today)}"), note="un día sin limit")
    probe("espn", ESPN.format(f"eng.1/scoreboard?dates={d(today)}&limit=200"), note="un día con limit (forma del conector)")
    sample_ids = {}
    for lg in LEAGUES:
        code, sb0, _ = probe("espn", ESPN.format(f"{lg}/scoreboard"), note="sin fecha")
        if isinstance(sb0, dict):
            rows[-1]["note"] += " · " + espn_structure(sb0)
            save(f"{lg}_scoreboard_default.json", sb0)
        found = upcoming = False
        for back in range(0, 21):          # un día a la vez, hacia atrás, hasta hallar partidos terminados
            day = today - timedelta(days=back)
            code, sb, _ = probe("espn", ESPN.format(f"{lg}/scoreboard?dates={d(day)}&limit=200"), note="un día")
            if not isinstance(sb, dict):
                break
            done = [e for e in sb.get("events", []) if ((e.get("status") or {}).get("type") or {}).get("completed")]
            if done:
                rows[-1]["note"] += " · " + espn_structure(sb)
                save(f"{lg}_scoreboard_{d(day)}.json", sb)
                sample_ids[lg] = done[-1]["id"]
                found = True
                break
        for fwd in range(0, 8):            # primer día con partidos por jugar
            day = today + timedelta(days=fwd)
            code, sbf, _ = probe("espn", ESPN.format(f"{lg}/scoreboard?dates={d(day)}&limit=200"), note="próximo")
            if isinstance(sbf, dict) and any(((e.get("status") or {}).get("type") or {}).get("state") == "pre"
                                             for e in sbf.get("events", [])):
                rows[-1]["note"] += " · " + espn_structure(sbf)
                save(f"{lg}_scoreboard_next.json", sbf)
                upcoming = True
                break
        rows.append({"source": "espn", "code": "resumen", "bytes": 0, "secs": 0, "url": lg,
                     "note": f"terminados: {'sí' if found else 'no (21 días)'}; próximos: {'sí' if upcoming else 'no (7 días)'}"})

    for lg in ("eng.1", "col.1", "uefa.champions"):
        if lg in sample_ids:
            code, sm, _ = probe("espn", ESPN.format(f"{lg}/summary?event={sample_ids[lg]}"), note="summary")
            if isinstance(sm, dict):
                keys = sorted(sm.keys())
                bx = [s.get("name") for t in (sm.get("boxscore") or {}).get("teams", []) for s in t.get("statistics", [])]
                form = [r.get("formation") for r in sm.get("rosters", [])]
                rows[-1]["note"] += f" · keys={keys}; boxscore={sorted(set(bx))}; formation={form}"
                save(f"{lg}_summary_{sample_ids[lg]}.json", sm)
    probe("espn", "https://site.web.api.espn.com/apis/site/v2/sports/soccer/eng.1/summary?event="
          + str(sample_ids.get("eng.1", "0")), note="host site.web")
    probe("espn", ESPN.format("eng.1/teams"), note="equipos")
    probe("espn", "https://site.api.espn.com/apis/v2/sports/soccer/eng.1/standings", note="tabla")

    # ---------------- football-data.org
    fd = os.environ.get("FOOTBALL_DATA_KEY")
    probe("football-data", "https://api.football-data.org/v4/competitions/PL/matches?status=FINISHED",
          note="sin key")
    if fd:
        probe("football-data", "https://api.football-data.org/v4/competitions/PL/matches?status=FINISHED",
              headers={"X-Auth-Token": fd}, note="con key")
    else:
        rows.append({"source": "football-data", "code": "sin key", "bytes": 0, "secs": 0, "url": "-",
                     "note": "agrega el secreto FOOTBALL_DATA_KEY"})

    # ---------------- API-Football
    af = os.environ.get("API_FOOTBALL_KEY")
    if af:
        probe("api-football", "https://v3.football.api-sports.io/status", headers={"x-apisports-key": af},
              note="con key")
    else:
        probe("api-football", "https://v3.football.api-sports.io/status", note="sin key")

    # ---------------- OpenLigaDB (Bundesliga)
    season = today.year if today.month >= 7 else today.year - 1
    code, ol, _ = probe("openligadb", f"https://api.openligadb.de/getmatchdata/bl1/{season}", note=f"temporada {season}")
    if isinstance(ol, list):
        rows[-1]["note"] += f" · {len(ol)} partidos"

    # ---------------- The Odds API
    ok = os.environ.get("ODDS_API_KEY")
    if ok:
        code, sports, hdr = probe("the-odds-api", f"https://api.the-odds-api.com/v4/sports?apiKey={ok}",
                                  note="lista de deportes (no gasta créditos)", hide=ok)
        if isinstance(sports, list):
            soccer = sorted(s["key"] for s in sports if s["key"].startswith("soccer_"))
            rows[-1]["note"] += f" · {len(soccer)} soccer: {', '.join(soccer)}"
            save("odds_sports.json", soccer)
        code, odds, hdr = probe("the-odds-api",
                                f"https://api.the-odds-api.com/v4/sports/soccer_epl/odds?apiKey={ok}"
                                "&regions=eu&markets=h2h,totals&oddsFormat=decimal", note="EPL h2h+totals", hide=ok)
        rows[-1]["note"] += f" · créditos restantes={hdr.get('x-requests-remaining') or hdr.get('X-Requests-Remaining')}"
        if isinstance(odds, list):
            save("odds_soccer_epl.json", odds[:4])
    else:
        probe("the-odds-api", "https://api.the-odds-api.com/v4/sports", note="sin key")

    # ---------------- reporte
    os.makedirs(OUT, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_at": stamp, "rows": rows}, f, ensure_ascii=False, indent=1)
    lines = [f"# Prueba de fuentes — {stamp}", "", "| fuente | código | bytes | s | url | notas |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        note = str(r["note"]).replace("|", "/")[:900]
        lines.append(f"| {r['source']} | {r['code']} | {r['bytes']} | {r['secs']} | `{r['url']}` | {note} |")
    md = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8").write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
