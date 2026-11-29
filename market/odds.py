"""Cuotas decimales: probabilidad de equilibrio, margen y probabilidad sin margen (1X2).

Solo librería estándar.
"""
from __future__ import annotations


def breakeven(odds: float) -> float:
    """Probabilidad mínima para no perder a largo plazo con esa cuota (1/cuota)."""
    if odds is None or odds <= 1.0:
        raise ValueError(f"cuota decimal inválida: {odds}")
    return 1.0 / odds


def no_vig(odds: list[float]) -> tuple[list[float], float]:
    """Quita el margen por normalización proporcional. Devuelve (probs, margen)."""
    imp = [breakeven(o) for o in odds]
    total = sum(imp)
    return [p / total for p in imp], total - 1.0


def valid_odds(*odds) -> bool:
    try:
        return all(o is not None and float(o) > 1.0 for o in odds)
    except (TypeError, ValueError):
        return False
