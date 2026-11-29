# Plugins

Todo se registra con un decorador de `core/registry.py` y se activa en un JSON.

## Agregar una liga

Una línea en `config/leagues.json`:

```json
{"code": "por.1", "name": "Primeira Liga", "country": "Portugal", "stage": 1, "odds_sport": "soccer_portugal_primeira_liga"},
```

`code` es el código de ESPN (`site.api.espn.com/apis/site/v2/sports/soccer/<code>/scoreboard`). Una copa va en `stage: 2` con `"pool": [...]`, la lista de ligas cuyo caché usa para el Elo, Dixon-Coles y el motor A. La matriz de GitHub Actions se arma sola desde este archivo.

## Agregar un chequeo

```python
# rules/checks/mi_chequeo.py
from core.registry import CHECKS

@CHECKS.register("mi_chequeo")
def mi_chequeo(ctx, params):
    # ctx: p_model, p_sel, pa_sel, pb_sel, has_odds, edge_nv, edge_be, label, m (partido)...
    return 0.7, "explicación que verá el panel"
```

Después se activa con su peso: `"mi_chequeo": {"enabled": true, "weight": 10, "params": {}}`.

## Agregar una bandera

Es igual, con `@FLAGS.register("NOMBRE")`. Devuelve `True` si se activa. En `config.json` se indican `action` (`force` o `cap`) y `verdict`.

## Agregar una fuente

Se crea `connectors/mi_fuente.py` con una clase `Connector` registrada en `CONNECTORS`. Para partidos (`kind="matches"`), `fetch(league, ...)` devuelve filas con las columnas de `connectors.base.MATCH_FIELDS`. Conviene probarla antes en `scripts/probe_sources.py` y escribir el conector solo si responde 200 desde Actions.
