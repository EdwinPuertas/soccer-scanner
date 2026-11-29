"""Motor de reglas enchufable (misma idea que nba-scanner).

Lee rules/config.json, carga los chequeos (rules/checks/*) y banderas
(rules/flags/*) registrados y evalúa un partido. Cada chequeo devuelve una
fracción 0..1 que se multiplica por su peso; el puntaje es 0..100. Las
banderas fuerzan ("force") o limitan ("cap") el veredicto.
"""
from __future__ import annotations

import json
import os

from core.registry import CHECKS, FLAGS, autodiscover
from market.odds import breakeven, no_vig, valid_odds

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
RANK = {"EVITAR": 0, "NEUTRO": 1, "VALOR": 2, "FUERTE": 3}
LABEL = ["1", "X", "2"]

autodiscover("rules.checks")
autodiscover("rules.flags")


def load_config(path: str | None = None) -> dict:
    with open(path or os.environ.get("RULES_CONFIG", CONFIG_PATH), encoding="utf-8") as f:
        return json.load(f)


def validate_config(cfg: dict) -> list[str]:
    errors = []
    for name in cfg.get("checks", {}):
        if name not in CHECKS:
            errors.append(f"chequeo '{name}' en config pero no registrado")
    for name, f in cfg.get("flags", {}).items():
        if name not in FLAGS:
            errors.append(f"bandera '{name}' en config pero no registrada")
        elif f.get("verdict") not in RANK or f.get("action") not in ("force", "cap"):
            errors.append(f"bandera '{name}': acción o veredicto inválido")
    if not any(c.get("enabled") for c in cfg.get("checks", {}).values()):
        errors.append("no hay chequeos activos")
    return errors


def context(m: dict, cfg: dict) -> dict:
    """Elige la selección (1, X o 2) y calcula ventajas frente al mercado."""
    w = float(cfg.get("pick", {}).get("blend_a", 0.5))
    pa, pb = list(map(float, m["p_a"])), list(map(float, m["p_b"]))
    if m.get("p_ens") and cfg.get("pick", {}).get("source", "ensamble") == "ensamble":
        pm = list(map(float, m["p_ens"]))      # ensamble con pesos del walk-forward
    else:
        pm = [w * a + (1 - w) * b for a, b in zip(pa, pb)]
    odds = m.get("odds") or {}
    has = valid_odds(odds.get("home"), odds.get("draw"), odds.get("away"))
    ctx = {"m": m, "p_model": pm, "has_odds": has}
    if has:
        o = [float(odds["home"]), float(odds["draw"]), float(odds["away"])]
        nv, margin = no_vig(o)
        edges = [(pm[k] - nv[k]) * 100 for k in range(3)]
        k = max(range(3), key=lambda i: edges[i])
        ctx.update(sel=k, odds_sel=o[k], p_novig=nv[k], p_breakeven=breakeven(o[k]),
                   edge_nv=edges[k], edge_be=(pm[k] - breakeven(o[k])) * 100, margin=margin, novig=nv)
    else:
        k = max(range(3), key=lambda i: pm[i])
        ctx.update(sel=k, odds_sel=None, p_novig=None, p_breakeven=None, edge_nv=None, edge_be=None,
                   margin=None, novig=None)
    ctx.update(p_sel=pm[k], pa_sel=pa[k], pb_sel=pb[k], label=LABEL[k],
               argmax_a=max(range(3), key=lambda i: pa[i]), argmax_b=max(range(3), key=lambda i: pb[i]))
    return ctx


def evaluate(m: dict, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    ctx = context(m, cfg)
    checks, total_w, total_pts = [], 0.0, 0.0
    for name, c in cfg["checks"].items():
        if not c.get("enabled"):
            continue
        frac, detail = CHECKS.get(name)(ctx, c.get("params", {}))
        frac = max(0.0, min(1.0, float(frac)))
        wgt = float(c["weight"])
        total_w += wgt
        total_pts += frac * wgt
        checks.append({"check": name, "points": round(frac * wgt, 1), "max": wgt, "detail": detail})
    score = round(100 * total_pts / total_w) if total_w else 0
    verdict = next(v for t, v in cfg["verdicts"] if score >= t)
    flags = []
    for name, f in cfg["flags"].items():
        if not f.get("enabled") or not FLAGS.get(name)(ctx, f.get("params", {})):
            continue
        flags.append(name)
        if f["action"] == "cap" and RANK[verdict] > RANK[f["verdict"]]:
            verdict = f["verdict"]
    forced = [cfg["flags"][n]["verdict"] for n in flags if cfg["flags"][n]["action"] == "force"]
    if forced:   # una bandera "force" manda sobre cualquier "cap"
        verdict = min(forced + [verdict], key=RANK.get)
    r = lambda x, n=4: None if x is None else round(float(x), n)
    return {"selection": ctx["label"], "favorite": "1X2"[max(range(3), key=lambda i: ctx["p_model"][i])],
            "p_model": r(ctx["p_sel"]), "p_a": r(ctx["pa_sel"]),
            "p_b": r(ctx["pb_sel"]), "p_novig": r(ctx["p_novig"]), "p_breakeven": r(ctx["p_breakeven"]),
            "odds": r(ctx["odds_sel"], 3), "edge_novig_pp": r(ctx["edge_nv"], 2),
            "edge_breakeven_pp": r(ctx["edge_be"], 2), "margin": r(ctx["margin"]),
            "engines_agree": ctx["argmax_a"] == ctx["argmax_b"],
            "score": score, "verdict": verdict, "flags": flags, "checks": checks,
            "version": cfg.get("version")}
