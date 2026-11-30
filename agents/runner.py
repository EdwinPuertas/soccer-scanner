"""Orquestador de agentes de UNA liga, con telemetría para el panel.

En GitHub Actions corre un job por liga (matriz). Cada corrida escribe:

    site/data/leagues/<liga>.json   pronósticos, agentes, backtest, historial, avisos
    data/<liga>/matches.csv         caché incremental (conector)
    data/<liga>/predictions.csv     pronósticos en vivo guardados antes del partido

Agentes: ingesta → pool → elo → features → motor_b → motor_a → mercado →
reglas → backtest → historial.

Uso:
    python -m agents.runner --league eng.1
    python -m agents.runner --league eng.1 --source synthetic --skip-backtest
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import traceback
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE_DATA = os.path.join(ROOT, "site", "data")
LEAGUES_CFG = os.path.join(ROOT, "config", "leagues.json")
TZ = ZoneInfo(os.environ.get("PANEL_TZ", "America/Bogota"))

from core.registry import CONNECTORS, autodiscover  # noqa: E402

autodiscover("connectors")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except Exception:
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def load_leagues() -> dict:
    cfg = json.load(open(LEAGUES_CFG, encoding="utf-8"))
    leagues = {l["code"]: {**cfg["defaults"], **l} for l in cfg["leagues"]}
    return {"defaults": cfg["defaults"], "leagues": leagues}


class Run:
    def __init__(self, league: dict):
        self.league = league
        self.events, self.agents, self.warnings, self.state = [], [], [], {}
        self.started = now_iso()

    def log(self, agent: str, msg: str, level: str = "info", **data):
        self.events.append({"t": now_iso(), "league": self.league["code"], "agent": agent,
                            "level": level, "msg": msg, **data})
        print(f"[{level:5}] {self.league['code']:<22} {agent:<10} {msg}")

    def warn(self, msg: str, kind: str = "datos"):
        self.warnings.append({"kind": kind, "msg": msg})

    def step(self, name: str, role: str, fn, required: bool = True):
        t0 = time.time()
        rec = {"name": name, "role": role, "status": "running", "started": now_iso()}
        try:
            out = fn(self) or {}
            rec.update(status=out.pop("status", "ok"), **out)
        except Exception as exc:
            rec.update(status="error", error=f"{type(exc).__name__}: {exc}")
            self.log(name, f"error: {exc}", "error", trace=traceback.format_exc()[-1200:])
            if required:
                rec["duration_s"] = round(time.time() - t0, 2)
                self.agents.append(rec)
                raise
        rec["duration_s"] = round(time.time() - t0, 2)
        self.agents.append(rec)
        return rec


# ---------------------------------------------------------------- agentes

def agent_ingesta(run: Run):
    from model.data import to_frame
    lg, src = run.league, run.state["source"]
    kw = dict(league=lg["code"], history_days=int(lg["history_days"]), lookahead_days=int(lg["lookahead_days"]),
              workers=int(lg["workers"]), today=run.state.get("today"), pool=lg.get("pool"))
    used, fallback = src, False
    try:
        conn = CONNECTORS.get(src)()
        rows, secs = conn.timed_fetch(**kw)
        if not rows:
            raise RuntimeError("la fuente devolvió 0 partidos")
        st = conn.last_fetch_stats or {}
        if st:
            run.log("ingesta", f"{src}: {st.get('dates_fetched', 0)} fechas descargadas, {st.get('dates_cached', 0)} "
                               f"en caché, {st.get('events_new', 0)} partidos nuevos, {st.get('summaries', 0)} resúmenes "
                               f"en {secs}s", "warn" if st.get("errors") else "info")
            for e in st.get("errors", [])[:5]:
                run.log("ingesta", e, "warn")
            if st.get("errors"):
                run.warn(f"{len(st['errors'])} descargas fallaron en {src}; se reintentan en la próxima corrida")
        run.state["fetch_stats"] = st
    except Exception as exc:
        if src == "synthetic":
            raise
        run.log("ingesta", f"{src} falló ({type(exc).__name__}: {str(exc)[:160]}); uso csv_cache", "warn")
        rows = CONNECTORS.get("csv_cache")().fetch(**kw)
        used, fallback = "csv_cache", True
        run.warn(f"{src} no respondió; se usa el caché anterior (puede estar desactualizado)", "fuente")
    df = to_frame(rows)
    df = df[~df["status_name"].isin(["STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED"])]
    run.state.update(df=df, data_source=used, fallback=fallback, raw_rows=rows)
    if used == "synthetic":
        run.warn("datos simulados: los pronósticos no corresponden a partidos reales", "fuente")
    played = int((df["valid_90"] == 1).sum())
    run.log("ingesta", f"{len(df)} partidos ({played} con resultado a 90'), fuente {used}")
    return {"status": "warn" if fallback else "ok", "records": int(len(df)),
            "detail": f"fuente {used}" + (" (respaldo)" if fallback else "")}


def agent_pool(run: Run):
    """Une la liga con su pool (copas) y con todos los cachés (calendario y Elo)."""
    from model.data import load_pool
    lg, all_codes = run.league, list(run.state["leagues"]["leagues"])
    own = {lg["code"]: run.state["raw_rows"]}
    if run.state["data_source"] == "synthetic":
        from connectors.synthetic import Synthetic
        for p in lg.get("pool", []):
            own[p] = Synthetic().fetch(p, history_days=int(lg["history_days"]), today=run.state.get("today"))
        everything = load_pool(list(own), own)
    else:
        everything = load_pool(all_codes, own)
    pool_codes = [lg["code"]] + list(lg.get("pool", []))
    missing = [p for p in lg.get("pool", []) if p not in set(everything["league"])]
    if missing:
        run.warn(f"pool incompleto: falta el caché de {', '.join(missing)}", "datos")
    run.state.update(everything=everything, pool_codes=pool_codes)
    n_pool = int(everything["league"].isin(pool_codes).sum())
    run.log("pool", f"pool {pool_codes}: {n_pool} partidos; todos los cachés: {len(everything)}")
    return {"records": n_pool, "detail": f"{len(pool_codes)} competiciones en el pool",
            "status": "warn" if missing else "ok"}


def agent_elo(run: Run):
    from model.elo import run_elo
    all_df, ratings = run_elo(run.state["everything"])
    run.state.update(everything=all_df, ratings=ratings)
    run.log("elo", f"{len(ratings)} equipos con Elo (global, todas las competiciones)")
    return {"records": len(ratings), "detail": "K=20, ventaja local 60, multiplicador por goles"}


def agent_features(run: Run):
    import pandas as pd
    from model.data import upcoming
    from model.features import build_features
    ev = run.state["everything"]
    pool = ev[ev["league"].isin(run.state["pool_codes"])].reset_index(drop=True)
    feat = build_features(pool)
    now = pd.Timestamp(run.state["now"])
    horizon = now + pd.Timedelta(days=int(run.league["lookahead_days"]) + 1)
    nxt = upcoming(feat[feat["league"] == run.league["code"]], now)
    nxt = nxt[nxt["date"] <= horizon]
    played = feat[feat["valid_90"] == 1]
    lg_played = played[played["league"] == run.league["code"]]
    for col, label in (("h_sot", "tiros al arco"), ("h_xg", "xG")):
        cov = float(lg_played[col].notna().mean()) if len(lg_played) else 0.0
        run.state[f"cov_{col}"] = cov
        if cov < 0.5:
            run.warn(f"{label}: solo {cov:.0%} de los partidos lo traen; esas features quedan vacías"
                     + (" (ESPN no publica xG para esta liga)" if col == "h_xg" else ""), "datos")
    if len(lg_played) < 100:
        run.warn(f"historial corto: {len(lg_played)} partidos con resultado en la liga", "muestra")
    run.state.update(feat=feat, next=nxt, pool=pool)
    run.log("features", f"{len(feat)} filas del pool; {len(nxt)} partidos próximos en {run.league['lookahead_days']} días")
    return {"records": int(len(nxt)), "detail": "shift(1) antes de cada rolling; tabla por temporada"}


def _base(run: Run) -> str:
    """Datos simulados nunca escriben en data/: van a out/."""
    return os.path.join(ROOT, "out") if run.state.get("data_source") == "synthetic" else ROOT


def _snapshot(run: Run):
    """En modo intradía carga el modelo del último reentreno diario (si tiene < 36 h)."""
    if run.state.get("mode") != "intraday":
        return None
    if "snap" not in run.state:
        from model.snapshot import load
        try:
            run.state["snap"] = load(_base(run), run.league["code"])
        except Exception as exc:
            run.log("motor_b", f"no se pudo cargar la instantánea: {exc}", "warn")
            run.state["snap"] = None
    return run.state["snap"]


def agent_motor_b(run: Run):
    import pandas as pd
    from model.dixon_coles import DixonColes
    pool, now = run.state["pool"], pd.Timestamp(run.state["now"])
    snap = _snapshot(run)
    if snap:
        dc = snap[0]
        pb, extra = dc.predict(run.state["next"]) if len(run.state["next"]) else ([], [])
        run.state.update(dc=dc, p_b=pb, b_extra=extra)
        run.log("motor_b", f"instantánea del reentreno {snap[3]['saved_at']} (hace {snap[3]['age_h']} h)")
        return {"records": len(extra), "detail": f"reentreno diario de hace {snap[3]['age_h']} h · "
                                                 f"γ {dc.gamma:.2f} · ρ {dc.rho:.3f} · {dc.n_train} partidos"}
    train = pool[(pool["valid_90"] == 1) & (pool["date"] >= now - pd.Timedelta(days=730))]
    dc = DixonColes().fit(train, ref=now)
    pb, extra = dc.predict(run.state["next"]) if len(run.state["next"]) else ([], [])
    run.state.update(dc=dc, p_b=pb, b_extra=extra)
    run.log("motor_b", f"Dixon-Coles con {dc.n_train} partidos: γ={dc.gamma:.3f}, ρ={dc.rho:.3f}")
    return {"records": len(extra), "detail": f"γ local {dc.gamma:.2f} · ρ {dc.rho:.3f} · {dc.n_train} partidos"}


def agent_motor_a(run: Run):
    from model.engine_a import EngineA
    feat = run.state["feat"]
    snap = _snapshot(run)
    if snap:
        eng = snap[1]
        pa = eng.predict(run.state["next"]) if len(run.state["next"]) else []
        run.state.update(engine_a=eng, p_a=pa)
        return {"records": len(pa), "detail": f"reentreno diario · {eng.backend} · {eng.n_train} partidos"}
    eng = EngineA().fit(feat[feat["res"] >= 0])
    pa = eng.predict(run.state["next"]) if len(run.state["next"]) else []
    run.state.update(engine_a=eng, p_a=pa)
    st = "ok" if eng.model is not None else "warn"
    if eng.model is None:
        run.warn(f"motor A sin entrenar ({eng.n_train} partidos < 150): devuelve frecuencias", "muestra")
    run.log("motor_a", f"{eng.backend} con {eng.n_train} partidos")
    return {"status": st, "records": len(pa), "detail": f"{eng.backend} · {eng.n_train} partidos"}


def agent_mercado(run: Run):
    from market.odds import no_vig, valid_odds
    nxt, odds = run.state["next"], {}
    src = "ninguna"
    conn = CONNECTORS.get("odds_api")()
    sport = run.league.get("odds_sport")
    if conn.available() and sport and run.state["data_source"] != "synthetic" and len(nxt):
        try:
            odds = conn.fetch(sport=sport, matches=nxt.to_dict("records"))
            src = "the-odds-api"
            st = conn.last_fetch_stats
            run.log("mercado", f"the-odds-api: {st.get('matched')} de {st.get('events')} eventos emparejados")
            if st.get("unmatched"):
                run.log("mercado", f"{st['unmatched']} eventos de cuotas sin pareja en ESPN", "warn")
        except Exception as exc:
            run.log("mercado", f"the-odds-api falló: {exc}", "warn")
    elif not sport:
        run.log("mercado", "la liga no tiene clave en The Odds API", "warn")
    for r in nxt.itertuples(index=False):   # respaldo: cuotas del scoreboard de ESPN
        if r.event_id not in odds and valid_odds(r.odds_home, r.odds_draw, r.odds_away):
            odds[r.event_id] = {"home": r.odds_home, "draw": r.odds_draw, "away": r.odds_away,
                                "provider": r.odds_provider or "espn"}
            src = src if src != "ninguna" else (r.odds_provider or "espn")
    for o in odds.values():
        o["novig"], o["margin"] = (lambda x: (round_probs(x[0]), round(x[1], 4)))(
            no_vig([float(o["home"]), float(o["draw"]), float(o["away"])]))
    run.state.update(odds=odds)
    run.log("mercado", f"{len(odds)} de {len(nxt)} partidos con cuota ({src})")
    cov = len(odds) / len(nxt) if len(nxt) else 0
    if len(nxt) and cov < 1:
        run.warn(f"{len(nxt) - len(odds)} de {len(nxt)} partidos sin cuota: su veredicto queda limitado a NEUTRO",
                 "cuotas")
    return {"status": "ok" if cov == 1 or not len(nxt) else "warn", "records": len(odds),
            "detail": f"{src} · cobertura {cov:.0%}"}


def round_probs(p, nd: int = 4) -> list[float]:
    """Redondea a nd decimales y asigna el residuo al mayor: la suma publicada es exactamente 1."""
    r = [round(float(x), nd) for x in p]
    k = max(range(len(r)), key=lambda i: r[i])
    r[k] = round(r[k] + (1.0 - sum(r)), nd)
    return r


def _check_sum(p, who):
    s = float(sum(p))
    if abs(s - 1.0) > 1e-6 or min(p) < 0:
        raise ValueError(f"{who}: probabilidades inválidas (suma {s})")
    return round(s, 6)


def agent_reglas(run: Run):
    import pandas as pd
    from model.calendar import Calendar
    from model.elo import EloBaseline
    from rules.engine import evaluate, load_config, validate_config
    cfg = load_config()
    errs = validate_config(cfg)
    if errs:
        raise ValueError("; ".join(errs))
    lgs = run.state["leagues"]["leagues"]
    cal = Calendar(run.state["everything"], {k: v["name"] for k, v in lgs.items()},
                   {k for k, v in lgs.items() if int(v.get("stage", 1)) == 2})
    feat, nxt, dc = run.state["feat"], run.state["next"], run.state["dc"]
    elo = EloBaseline().fit(feat[feat["res"] >= 0].tail(4000))
    p_elo = elo.predict(nxt) if len(nxt) else []
    preds, counts = [], {"FUERTE": 0, "VALOR": 0, "NEUTRO": 0, "EVITAR": 0}
    for i, r in enumerate(nxt.itertuples(index=False)):
        pa, pb, pe = [float(x) for x in run.state["p_a"][i]], [float(x) for x in run.state["p_b"][i]], \
            [float(x) for x in p_elo[i]]
        sums = {"A": _check_sum(pa, "motor A"), "B": _check_sum(pb, "motor B"), "elo": _check_sum(pe, "Elo")}
        when = pd.Timestamp(r.date)
        calendar = {"home": cal.team(r.home_id, r.event_id, when, r.league, False),
                    "away": cal.team(r.away_id, r.event_id, when, r.league, True)}
        from model.ensemble import combine
        pens = combine({"motor_a": [pa], "motor_b": [pb], "elo": [pe]}, run.state.get("ens_weights") or
                       {"motor_a": 1 / 3, "motor_b": 1 / 3, "elo": 1 / 3})[0].tolist()
        sums["ens"] = _check_sum(pens, "ensamble")
        m = {"p_a": pa, "p_b": pb, "p_ens": pens, "odds": run.state["odds"].get(r.event_id), "calendar": calendar,
             "n_home": int(r.h_n), "n_away": int(r.a_n)}
        ev = evaluate(m, cfg)
        counts[ev["verdict"]] += 1
        bx = run.state["b_extra"][i]
        preds.append({
            "event_id": r.event_id, "kickoff": when.isoformat(),
            "local_date": when.tz_convert(TZ).date().isoformat(),
            "local_time": when.tz_convert(TZ).strftime("%H:%M"),
            "home": {"id": r.home_id, "name": r.home, "abbr": r.home_abbr},
            "away": {"id": r.away_id, "name": r.away, "abbr": r.away_abbr},
            "venue": r.venue, "city": r.city, "neutral": int(r.neutral),
            "engines": {
                "ens": {"name": "Ensamble A + B + Elo", "p": round_probs(pens), "sum": sums["ens"],
                        "weights": run.state.get("ens_weights")},
                "A": {"name": "Motor A · gradient boosting", "p": round_probs(pa), "sum": sums["A"]},
                "B": {"name": "Motor B · Dixon-Coles", "p": round_probs(pb), "sum": sums["B"],
                      "lambda_h": bx["lambda_h"], "lambda_a": bx["lambda_a"], "over25": round(bx["over25"], 4),
                      "btts": round(bx["btts"], 4), "top_score": bx["top_score"],
                      "top_score_p": round(bx["top_score_p"], 4),
                      "params": {k: round(v, 4) for k, v in dc.params(r.home_id, r.away_id, r.neutral).items()}},
                "elo": {"name": "Línea base · Elo", "p": round_probs(pe), "sum": sums["elo"],
                        "elo_h": round(float(r.elo_h), 1), "elo_a": round(float(r.elo_a), 1)},
            },
            "agree": ev["engines_agree"], "odds": run.state["odds"].get(r.event_id),
            "rules": ev, "calendar": calendar, "n_home": int(r.h_n), "n_away": int(r.a_n),
            "formation": {"home": _last_formation(run, r.home_id), "away": _last_formation(run, r.away_id)},
        })
    run.state.update(preds=preds, counts=counts)
    run.log("reglas", f"{len(preds)} partidos evaluados: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return {"records": len(preds), "detail": f"v{cfg.get('version')} · " +
            " · ".join(f"{k} {v}" for k, v in counts.items())}


def _last_formation(run: Run, team: str):
    """Última formación registrada por ESPN para el equipo (dato, no entrada del modelo)."""
    import pandas as pd
    ev = run.state["everything"]
    parts = []
    for col_id, col_f in (("home_id", "h_formation"), ("away_id", "a_formation")):
        sub = ev[(ev[col_id] == team) & ev[col_f].astype(str).str.contains("-", regex=False)]
        parts.append(sub[["date", col_f]].rename(columns={col_f: "f"}))
    both = pd.concat(parts).sort_values("date")
    return None if both.empty else str(both["f"].iloc[-1])


def agent_backtest(run: Run):
    from backtest.walkforward import walk_forward
    import pandas as pd
    if run.state.get("mode") == "intraday" and run.state.get("snap"):
        prev = os.path.join(SITE_DATA, "leagues", f"{run.league['code']}.json")
        try:
            rep = json.load(open(prev, encoding="utf-8"))["backtest"]
            if rep and rep.get("n"):
                run.state["backtest"] = rep
                return {"status": "idle", "records": rep["n"], "detail": "se conserva el del reentreno diario"}
        except Exception:
            pass
    if run.state.get("skip_backtest"):
        return {"status": "idle", "records": 0, "detail": "omitido (--skip-backtest)"}
    rep = walk_forward(run.state["feat"], run.league["code"], weeks=int(run.league["backtest_weeks"]),
                       now=pd.Timestamp(run.state["now"]))
    run.state["backtest"] = rep
    if not rep["n"]:
        run.warn("backtest sin partidos suficientes", "muestra")
        return {"status": "warn", "records": 0, "detail": "sin datos suficientes"}
    m = rep["metrics"]
    run.log("backtest", f"{rep['n']} partidos en {rep['weeks']} jornadas · RPS A {m['motor_a']['rps']} · "
                        f"B {m['motor_b']['rps']} · Elo {m['elo']['rps']}")
    return {"records": rep["n"], "detail": f"RPS A {m['motor_a']['rps']} · B {m['motor_b']['rps']} · "
                                           f"Elo {m['elo']['rps']} · frec. {m['frecuencias']['rps']}"}


def agent_ensamble(run: Run):
    from model.ensemble import DEFAULT
    ens = (run.state.get("backtest") or {}).get("ensemble") or {}
    w = ens.get("weights") or dict(DEFAULT)
    if run.state.get("snap"):
        w = run.state["snap"][2] or w
    run.state["ens_weights"] = w
    txt = " · ".join(f"{k} {v:.2f}" for k, v in w.items())
    oos = ens.get("oos")
    if not oos:
        run.warn("ensamble con pesos iguales (sin backtest suficiente)", "muestra")
        return {"status": "warn", "records": 0, "detail": f"pesos iguales · {txt}"}
    best = min(oos, key=lambda m: oos[m]["rps"])
    run.log("ensamble", f"pesos {txt}; RPS fuera de muestra: ensamble {oos['ensamble']['rps']} "
                        f"(mejor modelo: {best} {oos[best]['rps']})")
    return {"records": ens["n_oos"], "detail": f"{txt} · RPS 2.ª mitad {oos['ensamble']['rps']} "
                                               f"vs B {oos['motor_b']['rps']}"}


def agent_reentreno(run: Run):
    """Solo en el reentreno diario: guarda la instantánea y registra qué cambió con los resultados de ayer."""
    import pandas as pd
    from model.snapshot import save
    if run.state.get("mode") != "daily":
        snap = run.state.get("snap")
        return {"status": "idle", "records": 0,
                "detail": f"usa el reentreno de {snap[3]['saved_at']}" if snap else "reentrena en cada corrida"}
    df = run.state["df"]
    yday = (pd.Timestamp(run.state["now"]).tz_convert(TZ) - pd.Timedelta(days=1)).date()
    local = df["date"].dt.tz_convert(TZ).dt.date
    new = df[(local == yday) & (df["completed"] == 1)]
    live = [r for r in (run.state.get("live") or {}).get("records", [])
            if pd.Timestamp(r["kickoff"]).tz_convert(TZ).date() == yday]
    hits = sum(int(max(range(3), key=lambda i: r["ensamble"][i]) == r["res"]) for r in live)
    bt = run.state.get("backtest") or {}
    oos = ((bt.get("ensemble") or {}).get("oos") or {})
    entry = {"date": str(yday), "retrained_at": now_iso(), "new_results": int(len(new)),
             "results": [f"{r.home} {int(r.hg)}-{int(r.ag)} {r.away}" for r in new.itertuples() if r.hg == r.hg][:20],
             "predicted_yesterday": len(live), "hits_ensemble": hits,
             "n_train_a": run.state["engine_a"].n_train, "n_train_b": run.state["dc"].n_train,
             "weights": run.state.get("ens_weights"),
             "rps_oos": {m: v["rps"] for m, v in oos.items()}}
    save(_base(run), run.league["code"], run.state["dc"], run.state["engine_a"], run.state.get("ens_weights"), entry)
    path = os.path.join(_base(run), "data", run.league["code"], "retrain_log.json")
    log = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    log = [e for e in log if e["date"] != entry["date"]] + [entry]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log[-120:], f, ensure_ascii=False, indent=1)
    run.state["retrain_log"] = log[-30:]
    run.log("reentreno", f"{len(new)} resultados de ayer ({yday}); pronosticados {len(live)}, "
                         f"acertados por el ensamble {hits}; modelo guardado")
    return {"records": int(len(new)), "detail": f"ayer {yday}: {len(new)} resultados · "
                                                f"{hits}/{len(live)} aciertos del ensamble · instantánea guardada"}


PRED_FIELDS = ["event_id", "predicted_at", "kickoff", "home", "away", "a_h", "a_d", "a_a", "b_h", "b_d", "b_a",
               "e_h", "e_d", "e_a", "n_h", "n_d", "n_a", "selection", "verdict", "score", "odds_h", "odds_d", "odds_a"]


def agent_historial(run: Run):
    """Guarda los pronósticos antes del partido y los compara con el resultado real."""
    import numpy as np
    import pandas as pd
    from backtest.metrics import rps_each
    path = os.path.join(ROOT, "data", run.league["code"], "predictions.csv")
    if run.state["data_source"] == "synthetic":
        path = os.path.join(ROOT, "out", run.league["code"], "predictions.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            rows = {r["event_id"]: r for r in csv.DictReader(f)}
    now = pd.Timestamp(run.state["now"])
    for p in run.state["preds"]:
        if pd.Timestamp(p["kickoff"]) <= now:
            continue   # ya empezó: se conserva el último pronóstico previo
        o = p.get("odds") or {}
        rows[p["event_id"]] = {
            "event_id": p["event_id"], "predicted_at": run.state["now"], "kickoff": p["kickoff"],
            "home": p["home"]["name"], "away": p["away"]["name"],
            **{f"a_{k}": v for k, v in zip("hda", p["engines"]["A"]["p"])},
            **{f"b_{k}": v for k, v in zip("hda", p["engines"]["B"]["p"])},
            **{f"e_{k}": v for k, v in zip("hda", p["engines"]["elo"]["p"])},
            **{f"n_{k}": v for k, v in zip("hda", p["engines"]["ens"]["p"])},
            "selection": p["rules"]["selection"], "verdict": p["rules"]["verdict"], "score": p["rules"]["score"],
            "odds_h": o.get("home", ""), "odds_d": o.get("draw", ""), "odds_a": o.get("away", "")}
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: r["kickoff"]):
            w.writerow(r)
    df = run.state["df"]
    res = df[df["valid_90"] == 1].set_index("event_id")
    live = []
    for r in sorted(rows.values(), key=lambda r: r["kickoff"]):
        if r["event_id"] not in res.index:
            continue
        m = res.loc[r["event_id"]]
        y = int(m["res"])
        pa = [float(r[f"a_{k}"]) for k in "hda"]
        pb = [float(r[f"b_{k}"]) for k in "hda"]
        pe = [float(r[f"e_{k}"]) for k in "hda"]
        pn = [float(r[f"n_{k}"]) for k in "hda"] if r.get("n_h") not in (None, "") else pe
        live.append({"ensamble": pn, "event_id": r["event_id"], "kickoff": r["kickoff"], "home": r["home"], "away": r["away"],
                     "hg": int(m["hg"]), "ag": int(m["ag"]), "res": y, "motor_a": pa, "motor_b": pb, "elo": pe,
                     "selection": r["selection"], "verdict": r["verdict"],
                     "hit_a": int(np.argmax(pa) == y), "hit_b": int(np.argmax(pb) == y)})
    cum = {}
    if live:
        y = np.array([x["res"] for x in live])
        for m in ("ensamble", "motor_a", "motor_b", "elo"):
            e = rps_each(np.array([x[m] for x in live]), y)
            for x, v, c in zip(live, e, np.cumsum(e) / np.arange(1, len(e) + 1)):
                x[f"rps_{m}"], x[f"cum_rps_{m}"] = round(float(v), 4), round(float(c), 4)
            cum[m] = round(float(e.mean()), 4)
    run.state["live"] = {"n": len(live), "rps": cum, "records": live[-200:], "pending": len(rows) - len(live)}
    run.log("historial", f"{len(rows)} pronósticos guardados; {len(live)} ya con resultado")
    return {"records": len(live), "detail": f"{len(live)} evaluados en vivo · {len(rows) - len(live)} pendientes"
            + (f" · RPS A {cum['motor_a']} · B {cum['motor_b']}" if cum else "")}


# ---------------------------------------------------------------- salida

def _read_retrain_log(code: str) -> list:
    path = os.path.join(ROOT, "data", code, "retrain_log.json")
    try:
        return json.load(open(path, encoding="utf-8"))[-30:]
    except Exception:
        return []


def recent_results(run: Run, days: int = 60) -> list[dict]:
    """Partidos terminados de los últimos `days` días con el pronóstico que tenían, si existe.

    Prioridad del pronóstico: el guardado antes del partido (en vivo) y, si no hay,
    el del walk-forward (también hecho solo con datos anteriores a esa jornada).
    """
    import pandas as pd
    df = run.state.get("df")
    if df is None or df.empty:
        return []
    now = pd.Timestamp(run.state["now"])
    done = df[(df["completed"] == 1) & (df["date"] >= now - pd.Timedelta(days=days))].sort_values("date")
    live = {r["event_id"]: r for r in (run.state.get("live") or {}).get("records", [])}
    wf = {r["event_id"]: r for r in (run.state.get("backtest") or {}).get("records", [])}
    out = []
    for r in done.itertuples(index=False):
        when = r.date.tz_convert(TZ)
        rec = {"event_id": r.event_id, "kickoff": r.date.isoformat(), "local_date": when.date().isoformat(),
               "local_time": when.strftime("%H:%M"), "home": r.home, "away": r.away,
               "hg": None if r.hg != r.hg else int(r.hg), "ag": None if r.ag != r.ag else int(r.ag),
               "status": r.status_name, "valid_90": int(r.valid_90), "res": int(r.res), "pred": None}
        src = live.get(r.event_id) or wf.get(r.event_id)
        if src:
            kind = "en vivo" if r.event_id in live else "walk-forward"
            p = src.get("ensamble") or src.get("motor_b")
            if p:
                k = max(range(3), key=lambda i: p[i])
                rec["pred"] = {"type": kind, "p": round_probs(p), "pick": "1X2"[k],
                               "model": "ensamble" if src.get("ensamble") else "motor B",
                               "hit": None if r.res < 0 else int(k == r.res)}
        out.append(rec)
    return out


def write_output(run: Run) -> str:
    from model.features import team_profiles
    lg, st = run.league, run.state
    preds = st.get("preds", [])
    teams = set()
    for p in preds:
        teams |= {p["home"]["id"], p["away"]["id"]}
    profiles = {}
    if "everything" in st and preds:
        ev = st["everything"]
        allp = team_profiles(ev[ev["home_id"].isin(teams) | ev["away_id"].isin(teams)],
                             st.get("ratings", {}), st.get("dc"))
        profiles = {t: allp.get(t) for t in teams}
    bt = st.get("backtest") or {}
    live = st.get("live") or {}
    agree = [p["agree"] for p in preds]
    kpis = {"upcoming": len(preds), "today": sum(1 for p in preds if p["local_date"] == st["today_local"]),
            **{k.lower(): v for k, v in (st.get("counts") or {}).items()},
            "agree_pct": round(100 * sum(agree) / len(agree), 1) if agree else None,
            "odds_coverage": round(len(st.get("odds", {})) / len(preds), 3) if preds else None,
            "live_n": live.get("n", 0), "live_rps": live.get("rps", {}),
            "backtest_n": bt.get("n", 0),
            "backtest_rps": {m: v["rps"] for m, v in (bt.get("metrics") or {}).items()},
            "ensemble_weights": st.get("ens_weights"),
            "ensemble_oos": {m: v["rps"] for m, v in ((bt.get("ensemble") or {}).get("oos") or {}).items()}}
    errors = [a for a in run.agents if a["status"] == "error"]
    out = {
        "league": {k: lg.get(k) for k in ("code", "name", "country", "stage", "odds_sport", "pool")},
        "generated_at": now_iso(), "started_at": run.started, "today_local": st["today_local"],
        "timezone": str(TZ), "mode": st.get("mode"), "data_source": st.get("data_source"),
        "model_trained_at": (st["snap"][3]["saved_at"] if st.get("snap") else
                             (now_iso() if st.get("mode") != "intraday" else None)),
        "retrain_log": st.get("retrain_log") or _read_retrain_log(lg["code"]), "fallback": st.get("fallback", False),
        "status": "error" if errors else ("warn" if any(a["status"] == "warn" for a in run.agents) else "ok"),
        "agents": run.agents, "events": run.events[-150:], "warnings": run.warnings, "kpis": kpis,
        "fetch_stats": st.get("fetch_stats"), "predictions": preds, "teams": profiles,
        "engine_a": {"backend": getattr(st.get("engine_a"), "backend", None),
                     "importances": st["engine_a"].importances() if st.get("engine_a") else []},
        "backtest": bt, "live": live, "results": recent_results(run),
        "disclaimer": "Proyecto académico. Los pronósticos son automáticos y tienen error. No es consejo de apuestas.",
    }
    os.makedirs(os.path.join(SITE_DATA, "leagues"), exist_ok=True)
    path = os.path.join(SITE_DATA, "leagues", f"{lg['code']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True)
    ap.add_argument("--source", default=os.environ.get("MATCH_SOURCE", "espn"))
    ap.add_argument("--skip-backtest", action="store_true")
    ap.add_argument("--today", help="YYYY-MM-DD (solo tests)")
    ap.add_argument("--mode", choices=["full", "daily", "intraday"], default=os.environ.get("RUN_MODE", "full"),
                    help="daily = reentreno diario (guarda instantánea); intraday = usa la instantánea; "
                         "full = reentrena sin guardar")
    a = ap.parse_args(argv)
    import pandas as pd
    leagues = load_leagues()
    if a.league not in leagues["leagues"]:
        raise SystemExit(f"liga '{a.league}' no está en config/leagues.json")
    run = Run(leagues["leagues"][a.league])
    now = pd.Timestamp(a.today, tz="UTC") + pd.Timedelta(hours=12) if a.today else pd.Timestamp.now(tz="UTC")
    run.state.update(source=a.source, leagues=leagues, skip_backtest=a.skip_backtest and a.mode != "daily",
                     mode=a.mode, now=now.isoformat(),
                     today=now.date(), today_local=now.tz_convert(TZ).date().isoformat())
    steps = [("ingesta", "Descarga calendario, resultados y estadísticas (caché incremental)", agent_ingesta, True),
             ("pool", "Une la liga con su pool y los demás cachés", agent_pool, True),
             ("elo", "Elo global previo a cada partido", agent_elo, True),
             ("features", "Features sin fuga (forma, descanso, tabla, tiros)", agent_features, True),
             ("motor_b", "Poisson bivariado Dixon-Coles", agent_motor_b, True),
             ("motor_a", "Gradient boosting multiclase", agent_motor_a, True),
             ("backtest", "Walk-forward por jornada (log-loss, Brier, RPS)", agent_backtest, False),
             ("ensamble", "Pesos del ensamble A + B + Elo (log-loss walk-forward)", agent_ensamble, False),
             ("mercado", "Cuotas 1X2 y probabilidad sin margen", agent_mercado, False),
             ("reglas", "Chequeos, banderas y veredicto", agent_reglas, True),
             ("historial", "Pronósticos en vivo frente a resultados", agent_historial, False),
             ("reentreno", "Reentreno diario con los resultados de ayer (4:00 a. m.)", agent_reentreno, False)]
    code = 0
    for name, role, fn, req in steps:
        try:
            run.step(name, role, fn, req)
        except Exception:
            code = 1
            done = {s["name"] for s in run.agents}
            for n2, r2, _, _ in steps:
                if n2 not in done:
                    run.agents.append({"name": n2, "role": r2, "status": "skipped", "detail": "no corrió"})
            break
        if name == "mercado" and "odds" not in run.state:
            run.state["odds"] = {}
    path = write_output(run)
    print(f"→ {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
