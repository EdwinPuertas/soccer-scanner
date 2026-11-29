"""Banderas incluidas. Cada una recibe (ctx, params) y devuelve True si se activa.

La acción (force/cap) y el veredicto se fijan en rules/config.json.
"""
from __future__ import annotations

from core.registry import FLAGS


@FLAGS.register("MUESTRA_INSUFICIENTE", description="Algún equipo con menos de min_matches partidos")
def muestra_insuficiente(ctx, p):
    return min(ctx["m"].get("n_home", 0), ctx["m"].get("n_away", 0)) < p["min_matches"]


@FLAGS.register("MOTORES_EN_DESACUERDO", description="Favorito distinto o Δ > max_diff en la selección")
def motores_en_desacuerdo(ctx, p):
    return ctx["argmax_a"] != ctx["argmax_b"] or abs(ctx["pa_sel"] - ctx["pb_sel"]) > p["max_diff"]


@FLAGS.register("EDGE_SOSPECHOSO", description="Ventaja frente a la cuota sin margen mayor que max_pp")
def edge_sospechoso(ctx, p):
    return ctx["has_odds"] and ctx["edge_nv"] > p["max_pp"]


@FLAGS.register("PARTIDO_SIN_CUOTA", description="No hay cuota 1X2 para el partido")
def partido_sin_cuota(ctx, p):
    return not ctx["has_odds"]
