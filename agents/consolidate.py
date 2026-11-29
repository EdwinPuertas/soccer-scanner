"""Job final: une los JSON de cada liga y calcula KPIs globales.

Lee site/data/leagues/*.json y escribe:
    site/data/index.json    ligas disponibles con su estado y KPIs (lo primero que lee el panel)
    site/data/status.json   KPIs globales, agentes por liga, avisos y eventos recientes
    site/data/history.json  KPIs de cada corrida (se versiona en el repo; últimas 300)

Uso: python -m agents.consolidate [--run-url URL]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE_DATA = os.path.join(ROOT, "site", "data")
CFG = os.path.join(ROOT, "config", "leagues.json")


def _wavg(pairs):
    pairs = [(v, n) for v, n in pairs if v is not None and n]
    tot = sum(n for _, n in pairs)
    return round(sum(v * n for v, n in pairs) / tot, 4) if tot else None


def consolidate(run_url: str | None = None) -> dict:
    cfg = json.load(open(CFG, encoding="utf-8"))
    order = [l["code"] for l in cfg["leagues"]]
    data = {}
    for path in glob.glob(os.path.join(SITE_DATA, "leagues", "*.json")):
        try:
            d = json.load(open(path, encoding="utf-8"))
            data[d["league"]["code"]] = d
        except Exception as exc:
            print(f"no se pudo leer {path}: {exc}")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    leagues = []
    for code in order:
        lg = next(l for l in cfg["leagues"] if l["code"] == code)
        d = data.get(code)
        if not d:
            leagues.append({"code": code, "name": lg["name"], "country": lg["country"], "status": "missing",
                            "detail": "sin datos: el job de esta liga no produjo salida"})
            continue
        leagues.append({"code": code, "name": d["league"]["name"], "country": d["league"]["country"],
                        "stage": d["league"]["stage"], "status": d["status"], "generated_at": d["generated_at"],
                        "data_source": d["data_source"], "fallback": d["fallback"], "kpis": d["kpis"],
                        "warnings": len(d["warnings"]),
                        "agents": [{"name": a["name"], "status": a["status"], "duration_s": a.get("duration_s")}
                                   for a in d["agents"]]})
    ok = [l for l in leagues if l["status"] != "missing"]
    k = lambda name: sum((l["kpis"].get(name) or 0) for l in ok)
    bt = {m: _wavg([(l["kpis"]["backtest_rps"].get(m), l["kpis"]["backtest_n"]) for l in ok])
          for m in ("frecuencias", "elo", "motor_a", "motor_b")}
    live = {m: _wavg([(l["kpis"]["live_rps"].get(m), l["kpis"]["live_n"]) for l in ok])
            for m in ("ensamble", "elo", "motor_a", "motor_b")}
    kpis = {"leagues_ok": sum(1 for l in leagues if l["status"] == "ok"),
            "leagues_warn": sum(1 for l in leagues if l["status"] == "warn"),
            "leagues_error": sum(1 for l in leagues if l["status"] in ("error", "missing")),
            "upcoming": k("upcoming"), "today": k("today"), "fuerte": k("fuerte"), "valor": k("valor"),
            "neutro": k("neutro"), "evitar": k("evitar"), "backtest_n": k("backtest_n"), "live_n": k("live_n"),
            "backtest_rps": bt, "live_rps": live}
    index = {"generated_at": now, "run_url": run_url, "leagues": leagues, "kpis": kpis,
             "disclaimer": "Proyecto académico. Los pronósticos son automáticos y tienen error. "
                           "No es consejo de apuestas."}
    status = {"generated_at": now, "run_url": run_url, "kpis": kpis,
              "warnings": [{"league": c, **w} for c, d in data.items() for w in d["warnings"]],
              "events": sorted([e for d in data.values() for e in d["events"]], key=lambda e: e["t"])[-300:]}
    hist_path = os.path.join(SITE_DATA, "history.json")
    history = json.load(open(hist_path)) if os.path.exists(hist_path) else []
    history.append({"t": now, "run_url": run_url, **{x: kpis[x] for x in
                    ("leagues_ok", "leagues_warn", "leagues_error", "upcoming", "fuerte", "valor", "neutro",
                     "evitar", "live_n")}, "live_rps": live, "backtest_rps": bt})
    os.makedirs(SITE_DATA, exist_ok=True)
    for name, obj in (("index.json", index), ("status.json", status), ("history.json", history[-300:])):
        with open(os.path.join(SITE_DATA, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-url")
    a = ap.parse_args(argv)
    idx = consolidate(a.run_url)
    k = idx["kpis"]
    print(f"ligas ok {k['leagues_ok']} · warn {k['leagues_warn']} · error {k['leagues_error']} · "
          f"partidos {k['upcoming']} · RPS backtest {k['backtest_rps']}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"### Corrida {idx['generated_at']}\n\n| Liga | Estado | Fuente | Partidos | FUERTE/VALOR/NEUTRO/EVITAR | RPS A · B · Elo (backtest) | Avisos |\n|---|---|---|---|---|---|---|\n")
            for l in idx["leagues"]:
                if l["status"] == "missing":
                    f.write(f"| {l['name']} | missing | – | – | – | – | – |\n")
                    continue
                kk, r = l["kpis"], l["kpis"]["backtest_rps"]
                f.write(f"| {l['name']} | {l['status']} | {l['data_source']} | {kk['upcoming']} | "
                        f"{kk.get('fuerte', 0)}/{kk.get('valor', 0)}/{kk.get('neutro', 0)}/{kk.get('evitar', 0)} | "
                        f"{r.get('motor_a')} · {r.get('motor_b')} · {r.get('elo')} | {l['warnings']} |\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
