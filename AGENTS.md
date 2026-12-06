# AGENTS.md

## Unified CLI (`ufc`) — preferred

```bash
pip install -e .                   # creates `ufc` in .venv/bin/ (requires Python >=3.10, see pyproject.toml)
playwright install chromium
ufc --help
ufc data build-index               # 1. data/events_index.json
ufc data scrape [--limit N] [--force]  # 2. data/fights.json, data/fighters_cache.json
ufc data features [--seed 42]      # 3. data/dataset.csv
ufc train [--quick] [--no-plot]    # 4. models/*.pkl + PNG (50 LGB + 20 XGB trials, slow)
ufc predict fight [--fighter-a X --fighter-b Y --weight-class Lightweight --rounds 3 --json --explain]  # 5. interactive if no args
ufc predict event --event "UFC 328: ..." [--exact] [--json]  # 6. table default
ufc backtest --start 2015-01-01 [--end ...] [--json]          # 7. backtest
ufc predict url <ufcstats URL> [--json]                       # 8. scrape + predict
ufc history [fighter] [--json]     # 9. Elo history (interactive if no arg)
ufc pipeline [--skip-train] [--skip-upcoming] [--seed 42]  # 1-4 (4 = próximo evento)
ufc info [--json]                  # data/model status
```

Global flags: `--model`, `--features`, `--data-dir`, `-v`/`-q`, `--version`. Legacy `python src/...` scripts remain functional (see below).

## Pipeline (sequential) — legacy
1. `python src/scraping/build_events_index.py` → `data/events_index.json` (URLs canonicalized to absolute form, index self-heals by deduplicating on event hash; skips upcoming/unfinished events)
2. `python src/scraping/scrape_ufc.py` → `data/fights.json`, `data/fighters_cache.json`
3. `python src/feature_engineering.py` → `data/dataset.csv`
4. `python src/train_model.py` → `models/ufc_stacking_ensemble.pkl` + `_meta.pkl` + feature importance PNG (run manually; also fits isotonic/Platt probability calibrators on nested-CV OOF and picks the best by test log loss — slow)
5. `python src/prediction/predict.py` — interactive CLI (SHAP). Args: `--model`, `--features`.
6. `python src/prediction/predict_event.py --event "UFC 328: ..."` — event JSON with winner probabilities. Args: `--exact`, `--model-path`, `--features-path`.
7. `python src/prediction/backtest.py --start 2015-01-01 [--end ...]` — no-lookahead backtest (accuracy/AUC/log-loss/calibration per year). Debut fights and draws/NCs are skipped. Args: `--model-path`, `--features-path`.
8. `python src/prediction/predict_url.py <ufcstats event URL>` — scrapes an event page (Playwright sync) and predicts all fights; table with probs + per-fighter UFC records. Skips fights whose fighters aren't in `fighters_cache.json` (or have 0 prior fights); marks fighters with <3 fights with `*`; rounds = 5 for title fights (belt icon) and the first page fight, else 3. Args: `--model-path`, `--features-path`.
9. `python src/fighter_history.py` — interactive Elo history.

To run the pipeline (skip step 4, run it by hand):
```bash
source .venv/bin/activate   # or .venv/Scripts/activate on Windows
# via ufc:
ufc pipeline --skip-train
# or legacy:
python src/scraping/build_events_index.py
python src/scraping/scrape_ufc.py
python src/feature_engineering.py
```

## Setup
- Activate the venv first — `.venv/bin/activate` on Linux/macOS, `.venv/Scripts/activate` on Windows. All scripts from repo root.
- Scraper needs `playwright install chromium` before first run (both `build_events_index.py` and `scrape_ufc.py` use Playwright async headless Chromium).
- Scrapers are resumable: `scrape_ufc.py` only processes events with `"scrapped": false` in `data/events_index.json`, flipping the flag per event; `build_events_index.py` preserves existing entries.
- Step 4 runs 50 random LightGBM + 20 random XGBoost hyperparameter trials (early stopping), then a nested-CV pass to calibrate probabilities — slow; run it manually and let it finish. Calibrators are fitted on out-of-fold stacking probabilities via an outer `TimeSeriesSplit(n_splits=5)` (no lookahead); `isotonic` and `platt` (`PlattCalibrator` in `ensemble_utils.py`) are compared on the test set by log loss and the winner is stored on the model (`model.calibrator_name`). `predict_proba` returns calibrated probabilities; `predict` still thresholds at 0.5.
- Model artifacts (`models/ufc_stacking_ensemble*.pkl` + the feature-importance PNG) are committed as regular git blobs — the Docker image build needs them; the repo does not use Git LFS. The frontend has `pnpm typecheck`.

## Architecture

### Model: Stacking Ensemble
`ChronologicalStackingEnsemble` (`src/ensemble_utils.py`) — **LightGBM + XGBoost + LogisticRegression** (Pipeline: imputer→scaler→LR) with a meta-LR, `TimeSeriesSplit(n_splits=5)` OOF. Metadata stores `raw_feature_cols`, `cat_cols`, `numeric_cols`, `feature_cols_final`, `model_type="stacking"`.

Single model, trained on the shared feature pipeline:
- **Winner** (binary): `ufc_stacking_ensemble.pkl` — prob fighter A wins (calibrated: see Setup note)

### Shared Modules
- `src/config.py` — paths and constants (`CUTOFF_DATE`, `ELO_K`, `ELO_INITIAL`, `WEIGHT_CLASSES`).
- `src/fighter_engine.py` — **single source of truth** for Elo, state tracking, feature computation, prediction rows, and `predict_fight()`.
- `src/stats_utils.py` — priors/shrinkage and composite-feature helpers.

`predict.py`, `predict_event.py`, `predict_url.py`, and `feature_engineering.py` all import from these modules — no duplicated logic. If you change feature logic, do it in `fighter_engine.py`.

Layout: shared library modules and the `feature_engineering.py`/`train_model.py` pipeline scripts live at `src/` root; scraping scripts live in `src/scraping/` and prediction scripts in `src/prediction/`. The `prediction/` entry scripts add `src/` to `sys.path` with a small bootstrap (`sys.path.insert(0, ...parents[1])`) so they can `from config import ...` and so the pickled models (which reference `ensemble_utils`, `fighter_engine`, ...) keep loading.

### Feature Engineering
- Fights processed **chronologically** with no lookahead. Priors accumulate incrementally via `PriorAccumulator.add()`.
- Fighter A/B sides **randomly assigned** per fight (`random.seed(42)` in `feature_engineering.py`). Seed change makes dataset non-deterministic.
- Bayesian shrinkage toward population priors (`shrink_rate`, `shrink_proportion` in `stats_utils.py`). Weight classes with <200 fights fall back to `"global"`.
- Elo uses variable K-factor (96/64/40/24 by experience bands) and >1 year inactivity decay.
- `CUTOFF_DATE = 2012-01-01` — fights before this are excluded from feature computation (post style-clash era).

### Prediction
- All scripts average predictions from both orderings (A→B and B→A) to remove order-dependent bias.
- `predict_event.py` filters out fights **after** event date before building states — critical to prevent lookahead.
- `predict.py` uses `shap.TreeExplainer` on LightGBM base; others skip SHAP.
- `constrain_round_probas()` was removed along with the round model (predictions performed worse than the majority-class baseline).
- Fighters with 0 prior fights are **skipped**; <3 fights triggers a warning.

### Data Integrity
- `data/` and `models/` are generated artifacts — don't edit by hand.
- Feature column changes in `train_model.py` must be mirrored in `fighter_engine.build_prediction_row()`.
- `dataset.csv` includes `finish_type` (KO/SUB/DEC/OTHER) and `finish_round` (1-5) target columns.
