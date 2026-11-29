"""Interfaz común de conectores (fuentes de datos). Solo librería estándar.

Para agregar una fuente nueva, crea connectors/mi_fuente.py:

    from connectors.base import Connector
    from core.registry import CONNECTORS

    @CONNECTORS.register("mi_fuente", kind="matches")
    class MiFuente(Connector):
        requires_env = ["MI_FUENTE_KEY"]

        def fetch(self, league, **kw):
            ...  # devuelve una lista de dicts con las columnas de MATCH_FIELDS

Tipos (kind): "matches" (calendario + resultados) y "odds" (cuotas 1X2).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")

# Columnas de un partido en el caché data/<liga>/matches.csv
MATCH_FIELDS = [
    "event_id", "league", "season", "date_utc", "state", "status_name", "completed", "valid_90",
    "home_id", "home", "home_abbr", "away_id", "away", "away_abbr", "hg", "ag",
    "venue", "city", "country", "neutral",
    "h_shots", "a_shots", "h_sot", "a_sot", "h_poss", "a_poss", "h_xg", "a_xg",
    "h_formation", "a_formation", "odds_home", "odds_draw", "odds_away", "odds_provider",
    "summary_ok",
]


class Connector:
    kind = "generic"
    requires_env: list[str] = []

    def __init__(self, **options):
        self.options = options
        self.last_fetch_stats: dict = {}

    def missing_env(self) -> list[str]:
        return [k for k in self.requires_env if not os.environ.get(k)]

    def available(self) -> bool:
        return not self.missing_env()

    def fetch(self, **kw):
        raise NotImplementedError

    def health(self) -> dict:
        missing = self.missing_env()
        if missing:
            return {"ok": False, "detail": f"faltan variables: {', '.join(missing)}"}
        return {"ok": True, "detail": "configurado"}

    def timed_fetch(self, **kw):
        t0 = time.time()
        data = self.fetch(**kw)
        return data, round(time.time() - t0, 2)


def get_json(url: str, headers: dict | None = None, timeout: int = 30, retries: int = 3):
    """GET con reintentos (429/5xx/timeout) y User-Agent de navegador."""
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json",
                                                   **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
        time.sleep(1.5 * (attempt + 1))
    raise last  # type: ignore[misc]
