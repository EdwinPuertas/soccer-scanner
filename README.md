# Soccer Scanner

Proyecto académico que pronostica partidos de fútbol (1X2, más/menos de 2.5, ambos marcan) en nueve competiciones. Usa dos motores (gradient boosting y Dixon-Coles), una línea base Elo, reglas transparentes y validación walk-forward. Todo se ve en un **panel de monitoreo** desplegado en Vercel. Tiene la misma arquitectura que [nba-scanner](https://github.com/EdwinPuertas/nba-scanner): plugins, runner con telemetría y GitHub Actions + Vercel.

> ⚠️ Es un proyecto de investigación y docencia. Los pronósticos son automáticos y tienen error. **No es consejo de apuestas.**

## Arquitectura

```
config/leagues.json ──► setup (matriz)
                          │
      ┌───────────────────┼─────────────────── job por liga, en paralelo ───┐
      ▼                   ▼                                                  ▼
   eng.1 · esp.1 · ita.1 · ger.1 · fra.1 · col.1 · usa.1        (etapa 1: ligas)
      │  ingesta → pool → elo → features → motor_b → motor_a → mercado → reglas → backtest → historial
      ▼
   uefa.champions · conmebol.libertadores                       (etapa 2: copas; usan el caché de su pool)
      ▼
   consolidar: une site/data/leagues/*.json → index.json, status.json, history.json → commit → Vercel
```

- **Una liga = una línea** en `config/leagues.json` (código de ESPN, nombre, etapa, clave de The Odds API, pool).
- **Descargas paralelas** dentro de cada job (`ThreadPoolExecutor`): un scoreboard por fecha y un summary por partido terminado. **Caché incremental** en `data/<liga>/matches.csv`. Las fechas cerradas quedan en `scanned.json` y no se vuelven a pedir.
- **Los IDs de equipo de ESPN son globales**, así que el Elo y el calendario cruzan competiciones: un equipo que juega Champions el martes aparece como "rotación probable" el sábado.
- **Plugins**: conectores (`connectors/`), chequeos (`rules/checks/`) y banderas (`rules/flags/`) se registran con un decorador y se activan en `rules/config.json` ([docs/plugins.md](docs/plugins.md)).

## Fuentes (probadas desde Actions: [probe/report.md](probe/report.md))

| Fuente | Resultado | Uso |
|---|---|---|
| ESPN `site.api.espn.com/.../soccer/<liga>/scoreboard?dates=YYYYMMDD` | 200 en las 9 ligas (un día por consulta; el rango de fechas da 400) | calendario, resultados, tiros, tiros al arco, posesión y cuotas DraftKings de partidos por jugar |
| ESPN `.../summary?event=<id>` | 200 | formación y cuotas previas al partido (`pickcenter`) de partidos ya jugados → comparación con el mercado en el backtest |
| OpenLigaDB | 200 | no hace falta (ESPN cubre la Bundesliga) |
| football-data.org, API-Football | 403 sin key | sin conector hasta que haya key y respondan 200 |
| The Odds API | 401 sin key | conector `odds_api` listo; se activa con el secreto `ODDS_API_KEY` |

ESPN no publica xG para estas ligas. Las features de xG quedan vacías y el panel lo avisa. El motor usa tiros al arco como aproximación.

## Modelos

| | Qué es | Salida |
|---|---|---|
| **Línea base Elo** | Elo global (K=20, local +60, multiplicador por goles) + logit ordenado | 1X2 |
| **Motor B** | Poisson bivariado Dixon-Coles con decaimiento temporal (ξ=0.0019/día) y regularización L2 | 1X2, más/menos 2.5, ambos marcan, marcador más probable |
| **Motor A** | LightGBM multiclase con features sin fuga: forma 5/10, goles, tiros y tiros al arco a favor y en contra, descanso, Elo, tabla (ppg y DG por partido), forma como local/visitante | 1X2 |

Cada motor devuelve **P(local)+P(empate)+P(visitante)=1**. El runner lo verifica (si no se cumple, el agente falla) y publica probabilidades redondeadas cuya suma es exactamente 1. El panel lo vuelve a verificar con los números sin redondear y muestra `Σ 100 % ✓` en cada barra. Los porcentajes enteros de las barras se redondean por mayor residuo para que siempre sumen 100.

**Validación walk-forward por jornada** (semana lunes–domingo): para cada jornada se entrena solo con partidos anteriores y se predice esa jornada. Métricas: **log-loss, Brier multiclase y RPS**, comparadas con las frecuencias, con el Elo y, en los partidos con cuota, con el **mercado sin margen**. Los partidos con prórroga o penales se excluyen del entrenamiento y la evaluación porque no se conoce el resultado a 90 minutos. Prueba de fuga en `tests/test_models.py`.

## Reglas (`rules/config.json`, detalle en [docs/reglas.md](docs/reglas.md))

p_modelo = promedio de los motores A y B. Se elige el resultado con mayor ventaja frente a la cuota sin margen. Sin cuota, se elige el más probable.

| Chequeo | Peso | Qué mide |
|---|---|---|
| ventaja_sin_margen | 30 | p_modelo − p_mercado sin margen (completo con +8 pp) |
| ventaja_equilibrio | 15 | p_modelo − 1/cuota (completo con +5 pp) |
| acuerdo_motores | 20 | mismo favorito y Δ entre A y B en la selección |
| muestra | 15 | partidos previos del equipo con menos historial (completo con 20) |
| calendario | 10 | partido hace < 72 h o en < 72 h; viaje internacional |
| rotacion | 10 | otra competición a ±3 días |

Banderas: **MUESTRA_INSUFICIENTE** (fuerza EVITAR), **MOTORES_EN_DESACUERDO**, **EDGE_SOSPECHOSO** (> 15 pp) y **PARTIDO_SIN_CUOTA** (las tres limitan a NEUTRO). Veredictos: FUERTE ≥ 75, VALOR ≥ 60, NEUTRO ≥ 45, EVITAR.

## Panel (`site/index.html`)

Selector de liga y vista "Todas"; pronósticos del día y de los próximos 7 días; tarjeta de partido con 1X2 de cada motor, Elo y mercado; marcador más probable; desglose de chequeos y banderas; análisis táctico comparativo; configuración de partido (sede real, neutral o invertida, recalculada con los parámetros de Dixon-Coles; el estilo es un supuesto declarado); historial de predicciones frente a resultados con RPS acumulado; backtest; estado de agentes por liga; avisos de datos incompletos.

## Despliegue

1. **Vercel**: Add New → Project → Import `EdwinPuertas/soccer-scanner`. Framework Preset **Other**. `vercel.json` ya fija `site/` como salida, sin build.
2. (Opcional) **Secrets** en GitHub → Settings → Secrets and variables → Actions: `ODDS_API_KEY` (cuotas de The Odds API; por defecto solo `h2h`, 1 crédito por liga y corrida). Sin ella se usan las cuotas DraftKings que publica ESPN.
3. **Actions → Agentes → Run workflow**. Después corre solo:
   - **04:00 (Bogotá) — reentreno diario** (`mode=daily`): descarga los resultados de ayer, reentrena el motor A, el motor B y los pesos del ensamble con todo el historial, corre el walk-forward, guarda el modelo en la caché de Actions (`model-<liga>-<run>`) y registra en `data/<liga>/retrain_log.json` cuántos resultados nuevos hubo y cuántos acertó el ensamble.
   - **01:05, 10:05 y 17:05 — intradía** (`mode=intraday`): actualizan calendario, resultados, Elo, features y cuotas, y predicen con el modelo del último reentreno (si tiene menos de 36 h; si no, reentrenan).

   Los horarios de GitHub Actions pueden retrasarse algunos minutos en horas de alta demanda.

## Uso local

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .                               # tests
python -m agents.runner --league eng.1 --source synthetic --skip-backtest
python -m agents.runner --league eng.1                                  # ESPN real (necesita red)
python -m agents.consolidate
cd site && python -m http.server 8000
```

## Estructura

```
config/      leagues.json (una línea por liga)
connectors/  espn (paralelo + caché), csv_cache, synthetic, odds_api
model/       elo, dixon_coles (motor B), features sin fuga, engine_a (motor A), calendar
backtest/    walk-forward por jornada y métricas (log-loss, Brier, RPS)
market/      cuota sin margen y de equilibrio
rules/       motor, config.json, checks/, flags/
agents/      runner por liga (telemetría) y consolidate
site/        panel (index.html + data/)
scripts/     probe_sources.py (workflow "Probar fuentes")
tests/       fixtures reales de ESPN, modelos, fuga, reglas, corrida completa
```
