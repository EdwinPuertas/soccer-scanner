"""Chequeos incluidos. Cada uno recibe (ctx, params) y devuelve (fracción 0..1, detalle).

Para agregar uno: crea rules/checks/mi_chequeo.py con @CHECKS.register("mi_chequeo")
y actívalo con su peso en rules/config.json.
"""
from __future__ import annotations

from core.registry import CHECKS


def _teams(ctx) -> list[str]:
    """Equipos cuyo calendario importa para la selección (X: ambos)."""
    return {"1": ["home"], "2": ["away"], "X": ["home", "away"]}[ctx["label"]]


@CHECKS.register("ventaja_sin_margen", description="p_modelo − p_mercado sin margen")
def ventaja_sin_margen(ctx, p):
    if not ctx["has_odds"]:
        return 0.0, "sin cuota"
    e = ctx["edge_nv"]
    return max(0.0, e) / p["full_pp"], f"{e:+.1f} pp frente a {ctx['p_novig']:.1%} sin margen"


@CHECKS.register("ventaja_equilibrio", description="p_modelo − 1/cuota")
def ventaja_equilibrio(ctx, p):
    if not ctx["has_odds"]:
        return 0.0, "sin cuota"
    e = ctx["edge_be"]
    return max(0.0, e) / p["full_pp"], f"{e:+.1f} pp frente a {ctx['p_breakeven']:.1%} de equilibrio (cuota {ctx['odds_sel']:.2f})"


@CHECKS.register("acuerdo_motores", description="Motores A y B coinciden en favorito y probabilidad")
def acuerdo_motores(ctx, p):
    d = abs(ctx["pa_sel"] - ctx["pb_sel"])
    if ctx["argmax_a"] != ctx["argmax_b"]:
        return 0.0, f"favorito distinto (A: {'1X2'[ctx['argmax_a']]}, B: {'1X2'[ctx['argmax_b']]}); Δ {d:.1%}"
    return 1 - d / p["max_diff"], f"mismo favorito; Δ {d:.1%} en {ctx['label']}"


@CHECKS.register("muestra", description="Partidos previos de cada equipo en el historial")
def muestra(ctx, p):
    n = min(ctx["m"].get("n_home", 0), ctx["m"].get("n_away", 0))
    return n / p["good_matches"], f"mínimo {int(n)} partidos (local {int(ctx['m'].get('n_home', 0))}, visitante {int(ctx['m'].get('n_away', 0))})"


@CHECKS.register("calendario", description="Partidos en ±72 h y viaje")
def calendario(ctx, p):
    cal = ctx["m"].get("calendar") or {}
    frac, notes = 1.0, []
    for side in _teams(ctx):
        c = cal.get(side) or {}
        if c.get("prev_h") is not None and c["prev_h"] < p["window_h"]:
            frac -= p["prev_penalty"] / len(_teams(ctx))
            notes.append(f"{side}: jugó hace {c['prev_h']:.0f} h")
        if c.get("next_h") is not None and c["next_h"] < p["window_h"]:
            frac -= p["next_penalty"] / len(_teams(ctx))
            notes.append(f"{side}: juega en {c['next_h']:.0f} h")
        if c.get("travel"):
            frac -= p["travel_penalty"] / len(_teams(ctx))
            notes.append(f"{side}: {c['travel']}")
    return frac, "; ".join(notes) or "sin partidos a menos de 72 h"


@CHECKS.register("rotacion", description="Copa u otra competición a ±3 días: rotación probable")
def rotacion(ctx, p):
    cal = ctx["m"].get("calendar") or {}
    hits = [f"{s}: {cal[s]['other_comp']}" for s in _teams(ctx) if (cal.get(s) or {}).get("other_comp")]
    if hits:
        return p["score_if_rotation"], "rotación probable — " + "; ".join(hits)
    return 1.0, "sin otra competición cerca"
