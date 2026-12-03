# UFC Fight Predictor

Pipeline de machine learning que predice el ganador de peleas de UFC a partir de datos scrapeados de [ufcstats.com](http://ufcstats.com). Combina un **stacking ensemble** (LightGBM + XGBoost + regresión logística) con ingeniería de features cronológica y sin *lookahead*, calibración de probabilidades y explicaciones SHAP.

**Stack:** Python · LightGBM · XGBoost · scikit-learn · FastAPI · React · Vite · Tailwind

## Deploy

La aplicación está publicada en:

**`https://<tu-deploy>.vercel.app`** <!-- TODO: reemplazar por la URL real del deploy -->

Se puede usar sin instalar nada: predecir una pelea, ver rankings Elo, el historial de eventos y las probabilidades de todos los combates de un evento.

Corre en Vercel como un contenedor único (el `Dockerfile` de la raíz compila el frontend y sirve la SPA + la API). El contenedor escala a cero a los 5 minutos sin tráfico, así que la primera visita puede tardar unos segundos.

Para correrla localmente: `ufc web` (ver [Web local](#web-local)) o `docker compose up --build`.

## Cómo usar el CLI

### Instalación

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                 # instala el binario `ufc`
playwright install chromium      # sólo para scrapear (`ufc data scrape`, `ufc predict url`)
ufc --help
```

### Comandos

| Comando | Qué hace |
|---|---|
| `ufc data build-index` | Índice de eventos → `data/events_index.json` |
| `ufc data scrape [--limit N] [--force]` | Combates → `data/fights.json`, `fighters_cache.json` |
| `ufc data features [--seed 42]` | Features → `data/dataset.csv` |
| `ufc train [--quick] [--no-plot]` | Entrena el stacking ensemble |
| `ufc predict fight ...` | Predice una pelea (interactivo sin argumentos) |
| `ufc predict event --event "..."` | Predice todos los combates de un evento |
| `ufc predict url <ufcstats URL>` | Scrapea un evento y lo predice |
| `ufc backtest --start YYYY-MM-DD` | Evalúa el modelo sin *lookahead* |
| `ufc history [fighter]` | Historial Elo de un peleador |
| `ufc pipeline [--skip-train]` | build-index → scrape → features |
| `ufc info [--json]` | Estado de datos y modelo |
| `ufc web [--host] [--port]` | UI web + API JSON |

Todos los comandos de predicción y análisis aceptan `--json`. Flags globales: `--model`, `--features`, `--data-dir`, `-v`/`-q`, `--version`. Ver `ufc <command> --help`.

### Web local

API + UI en un solo proceso:

```bash
cd frontend && pnpm install && pnpm run build && cd ..
ufc web                      # http://localhost:8000
```

Hot reload (dos terminales):

```bash
ufc web                      # API en http://127.0.0.1:8000
cd frontend && pnpm run dev  # UI en http://localhost:5173
```

## Detalles técnicos

### Datos

Todo sale de ufcstats.com (Playwright, Chromium headless): unas 9.000 peleas y 2.800 peleadores al momento de escribir. El procesamiento es **cronológico** y desde `2012-01-01`; nada de lo que se calcula para un combate usa información posterior a su fecha.

- `data/fights.json` — peleas con estadísticas por peleador.
- `data/fighters_cache.json` — estado acumulado por peleador.
- `data/dataset.csv` — features + target, generado por `ufc data features`.

Los scrapers son reanudables: `scrape_ufc.py` sólo procesa eventos con `"scrapped": false` en el índice.

### Feature engineering

- **Sin lookahead:** los estados y priors se acumulan pelea a pelea, en orden cronológico.
- **Elo** con K-factor variable por bandas de experiencia (96/64/40/24) y decaimiento por inactividad mayor a un año.
- **Ventanas rodantes** sobre las últimas 5 peleas (variación de Elo, victorias, actividad).
- **Bayesian shrinkage** de las estadísticas hacia priors poblacionales; las clases de peso con menos de 200 combates caen a `"global"`.
- **Features compuestas** (diferenciales y ratios entre ambos peleadores) ajustadas por *gain*.
- **Lados A/B aleatorios** por pelea, para que el modelo no aprenda sesgo de posición.

La lógica vive en `src/fighter_engine.py` (fuente única de Elo, estados y armado de filas) y `src/stats_utils.py` (priors y shrinkage).

### El modelo: stacking ensemble

`ChronologicalStackingEnsemble` (`src/ensemble_utils.py`):

- **Base:** LightGBM + XGBoost + regresión logística (Pipeline `imputer → scaler → LR`).
- **Meta:** una regresión logística entrenada sobre las predicciones *out-of-fold* de los tres modelos base, con `TimeSeriesSplit(n_splits=5)` para respetar el orden temporal.
- **Búsqueda de hiperparámetros:** 50 trials aleatorios de LightGBM + 20 de XGBoost con *early stopping*.
- **Target:** binario — probabilidad de que el peleador A gane.
- **Split cronológico:** train / validación / test, sin mezclar fechas.

Al predecir, el modelo corre la pelea en ambos órdenes (A→B y B→A) y promedia, para eliminar el sesgo de orden.

### Calibración

- Se ajustan dos calibradores, **isotonic** y **platt**, sobre las probabilidades *out-of-fold* del ensemble, usando un `TimeSeriesSplit` anidado (otra vez, sin lookahead).
- Se comparan en el set de test por **log loss** y el ganador se guarda en `model.calibrator_name` (vía `PlattCalibrator` en `ensemble_utils.py`).
- `predict_proba` devuelve probabilidades **calibradas**; `predict` sigue umbralizando en 0.5.

### Explicabilidad

`ufc predict fight --explain` usa `shap.TreeExplainer` sobre el LightGBM base y devuelve las features que más empujaron la predicción, ordenadas por valor absoluto. El vector SHAP que se muestra corresponde al orden que favoreció al ganador.

### Evaluación

`ufc backtest` reconstruye el estado de cada peleador usando sólo combates anteriores a la fecha del evento y reporta accuracy, AUC, log loss y calibración por año. Omite debuts, empates y sin resultado. Las métricas del último entrenamiento quedan guardadas en `models/ufc_stacking_ensemble_meta.pkl`.

### API y frontend

- **Backend:** FastAPI (`src/web/app.py`). Al arrancar carga datos y modelo una sola vez (`src/web/service.py`) y responde desde memoria. Las predicciones usan el mismo camino que la CLI (`fighter_engine.predict_fight`), así que API y CLI nunca divergen.
- **Endpoints:** `/api/health`, `/api/fighters`, `/api/predict/fight`, `/api/predict/event`, `/api/events`, `/api/events/history`, `/api/rankings`, `/api/fighter`, `/api/model`.
- **Frontend:** React 19 + Vite + Tailwind 4 + TanStack Query, con páginas de pelea, peleador, rankings, historial y modelo.

### Automatización

- `weekly-data-update` (domingo 06:00 UTC) scrapea eventos nuevos, regenera `dataset.csv` y commitea `data/`.
- El modelo se reentrena a mano cuando hace falta: `ufc train` (es lento) y después se commitean los artefactos de `models/`.

### Estructura

```
src/
  scraping/            Playwright: índice de eventos y combates
  feature_engineering.py
  train_model.py       búsqueda de hiperparámetros + stacking + calibración
  fighter_engine.py    Elo, estados, features y predict_fight (fuente única)
  ensemble_utils.py    ChronologicalStackingEnsemble + calibradores
  prediction/          predicción, eventos, URLs y backtest
  web/                 FastAPI + servicio en memoria
  cli/                 comandos `ufc`
frontend/              React + Vite (SPA servida por FastAPI)
data/                  artefactos scrapeados (generados)
models/                modelo entrenado (versionado)
tests/                 pytest
.github/workflows/     actualización de datos
```

### Tests

```bash
pip install -e ".[dev]"
pytest
```
