"""In-memory prediction service shared by every web request.

Loads the data, model and fighter states once at startup, then answers
predictions, rankings and profiles from memory. All prediction calls reuse the
exact same code path as the CLI (``fighter_engine.predict_fight``).
"""
from __future__ import annotations

import json
import math
import sys
import threading
import warnings
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from config import (
    CUTOFF_DATE,
    FEATURE_COLS_PATH,
    FIGHTERS_CACHE_PATH,
    FIGHTS_PATH,
    MODEL_PATH,
    WEIGHT_CLASSES,
)
from fighter_engine import (
    build_fighter_states,
    build_prediction_row,
    compute_stats_from_state,
    make_initial_state,
)
from fighter_history import build_history
from names import canonical_fighter, canonical_weight_class, fighter_suggestions
from stats_utils import compute_priors, load_fighter_cache, load_fights
from web.errors import (
    ConflictError,
    ModelLoadError,
    NotFoundError,
    ValidationError,
)
from web.event_history import compute_event_predictions
from web.rankings import (
    build_fighter_meta,
    build_ranking_records,
    rankings_payload,
)
from web.upcoming import load_upcoming_event


def _clean(value):
    """Convert numpy/pandas scalars into JSON-serializable Python types."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _num(value, digits: int = 2) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(f):
        return None
    return round(f, digits)


def _pct(value, digits: int = 1) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(f):
        return None
    return round(f * 100.0, digits)


def _format_value(value, kind: str) -> str | None:
    if value is None:
        return None
    if kind == "str":
        return str(value)
    if kind == "record":
        return str(value)
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(f):
        return None
    if kind == "int":
        return f"{int(round(f)):,}".replace(",", ".")
    if kind == "cm":
        return f"{f:.0f} cm"
    if kind == "pct1":
        return f"{f:.1f}%"
    if kind == "pct0":
        return f"{f:.0f}%"
    if kind == "days":
        return f"{int(round(f))} d"
    if kind == "elo":
        return f"{f:.0f}"
    return f"{f:.2f}"


def _row(label: str, a, b, kind: str = "float", diff: bool = True) -> dict:
    fa = _format_value(a, kind)
    fb = _format_value(b, kind)
    delta = None
    if diff and kind not in ("str", "record") and a is not None and b is not None:
        try:
            av, bv = float(a), float(b)
            if not (np.isnan(av) or np.isnan(bv)):
                diff_value = av - bv
                if kind == "pct1":
                    delta = f"{diff_value:+.1f} pp"
                elif kind == "pct0":
                    delta = f"{diff_value:+.0f} pp"
                elif kind in ("int", "cm", "elo", "days"):
                    delta = f"{diff_value:+.0f}"
                else:
                    delta = f"{diff_value:+.2f}"
        except (TypeError, ValueError):
            pass
    return {"label": label, "a": fa, "b": fb, "diff": delta}


def _streak(feat: dict) -> str:
    wins = feat.get("current_win_streak", 0)
    losses = feat.get("current_losing_streak", 0)
    if wins:
        return f"{wins}V"
    if losses:
        return f"{losses}D"
    return "-"


class PredictorService:
    def __init__(
        self,
        fights_path: Path | str = FIGHTS_PATH,
        cache_path: Path | str = FIGHTERS_CACHE_PATH,
        model_path: Path | str = MODEL_PATH,
        features_path: Path | str = FEATURE_COLS_PATH,
        upcoming_path: Path | str | None = None,
    ):
        self.fights_path = Path(fights_path)
        self.cache_path = Path(cache_path)
        self.model_path = Path(model_path)
        self.features_path = Path(features_path)
        self.upcoming_path = (
            Path(upcoming_path) if upcoming_path
            else self.fights_path.parent / "upcoming_event.json"
        )

        self.fights: list = []
        self.cache: dict = {}
        self.model = None
        self.feature_meta: dict = {}
        self.priors: dict = {}
        self.states: dict = {}
        self.fighter_meta: dict = {}
        self.ranking_records: list = []
        self.names: list[str] = []

        self.loaded = False
        self.warmup_ok = False
        self.load_error: str | None = None
        self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._event_cache: OrderedDict = OrderedDict()
        self._upcoming_cache: OrderedDict = OrderedDict()
        self._profile_cache: OrderedDict = OrderedDict()
        self._inflight_locks: dict[tuple, threading.Lock] = {}
        self._shap_explainer = None
        self._event_index: list[dict] = []

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        started = datetime.now()
        self.fights = load_fights(self.fights_path)
        self.cache = load_fighter_cache(self.cache_path)
        self.feature_meta = joblib.load(self.features_path)

        self.priors = compute_priors(self.fights)
        self.states = build_fighter_states(self.fights, self.cache)
        self.fighter_meta = build_fighter_meta(self.fights)
        self.ranking_records = build_ranking_records(
            self.cache, self.states, self.fighter_meta
        )
        self.names = sorted(set(self.cache) | set(self.states))
        self._event_index = self._build_event_index()

        self.load_error = None
        self.loaded = True
        elapsed = (datetime.now() - started).total_seconds()
        print(
            f"[web] service ready in {elapsed:.1f}s - "
            f"{len(self.fights)} fights, {len(self.states)} fighters, "
            f"{len(self._event_index)} events"
        )

    def ensure_loaded(self) -> None:
        """Load data on first use; record and re-raise load errors."""
        if self.loaded:
            return
        with self._load_lock:
            if self.loaded:
                return
            try:
                self.load()
            except Exception as exc:
                self.load_error = str(exc)
                print(f"[web] error al cargar datos/modelo: {exc}", file=sys.stderr)
                print(
                    "  Comprueba data/fights.json, data/fighters_cache.json y "
                    "models/ufc_stacking_ensemble*.pkl; entrena con: ufc train",
                    file=sys.stderr,
                )
                raise

    def _ensure_model(self):
        if self.model is not None:
            return self.model
        with self._model_lock:
            if self.model is None:
                try:
                    self.model = joblib.load(self.model_path)
                except Exception as exc:
                    raise ModelLoadError(
                        f"No se pudo cargar el modelo: {exc}. Entrená con: ufc train"
                    ) from exc
        return self.model

    def _build_event_index(self) -> list[dict]:
        events: dict[tuple[str, str], dict] = {}
        for fight in self.fights:
            name = fight.get("event_name") or ""
            date = fight.get("event_date") or ""
            if not name or not date:
                continue
            entry = events.setdefault((name, date), {
                "event_name": name,
                "date": date,
                "n_fights": 0,
                "n_results": 0,
                "in_index": False,
                "scrapped": True,
            })
            entry["n_fights"] += 1
            if fight.get("winner") in (fight.get("fighter_1"), fight.get("fighter_2")):
                entry["n_results"] += 1

        index_path = self.fights_path.parent / "events_index.json"
        if index_path.exists():
            try:
                with open(index_path, "r", encoding="utf-8") as fh:
                    index_events = json.load(fh)
            except Exception:
                index_events = []
            for item in index_events:
                name = item.get("name") or ""
                date = item.get("date") or ""
                if not name or not date:
                    continue
                entry = events.setdefault((name, date), {
                    "event_name": name,
                    "date": date,
                    "n_fights": 0,
                    "n_results": 0,
                    "in_index": True,
                    "scrapped": bool(item.get("scrapped")),
                })
                entry["in_index"] = True
                entry["scrapped"] = bool(item.get("scrapped"))

        today = datetime.now().strftime("%Y-%m-%d")
        items = list(events.values())
        for entry in items:
            entry["status"] = "upcoming" if entry["date"] >= today else "past"
            entry["predictable"] = entry["n_fights"] > 0
        items.sort(key=lambda e: (e["date"], e["event_name"]), reverse=True)
        return items

    # --------------------------------------------------------------- helpers
    def _summary(self, name: str) -> dict:
        state = self.states.get(name) or make_initial_state()
        info = self.fighter_meta.get(name) or {}
        entry = self.cache.get(name) or {}
        age = None
        dob = entry.get("dob")
        if dob:
            try:
                age = round((datetime.now() - datetime.strptime(dob, "%Y-%m-%d")).days / 365.25, 1)
            except ValueError:
                age = None
        wins = int(state.get("wins", 0))
        losses = int(state.get("losses", 0))
        draws = int(state.get("draws", 0))
        return {
            "name": name,
            "record": f"{wins}-{losses}-{draws}",
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "no_contests": int(state.get("no_contests", 0)),
            "total_fights": int(state.get("total_fights", 0)),
            "elo": round(float(state.get("elo", 1500.0)), 1),
            "stance": entry.get("stance") if entry.get("stance") not in (None, "null") else "Unknown",
            "height_cm": _num(entry.get("height_cm"), 0),
            "reach_cm": _num(entry.get("reach_cm"), 0),
            "weight_lbs": _num(entry.get("weight_lbs"), 0),
            "age": age,
            "last_fight_date": info.get("last_date") or None,
            "last_fight_category": info.get("last_category") or None,
            "division": info.get("division"),
            "gender": info.get("gender"),
            "in_cache": name in self.cache,
            "has_history": state.get("total_fights", 0) > 0,
        }

    def _require_fighter(self, name: str) -> str:
        canonical = canonical_fighter(name, self.cache, self.states)
        if canonical in self.cache or canonical in self.states:
            return canonical
        raise NotFoundError(
            f"Peleador no encontrado: {name}",
            suggestions=fighter_suggestions(name, self.names),
        )

    def _research_warnings(self, summaries: list[dict]) -> list[str]:
        warnings_out = []
        for summary in summaries:
            name = summary["name"]
            if summary["total_fights"] == 0:
                warnings_out.append(
                    f"{name} no tiene peleas previas registradas desde 2012; la predicción es poco fiable."
                )
            elif summary["total_fights"] < 3:
                warnings_out.append(
                    f"{name} tiene solo {summary['total_fights']} pelea(s) desde 2012 (<3); predicción poco fiable."
                )
            if not summary["in_cache"]:
                warnings_out.append(f"{name} no tiene ficha física en la caché (altura/alcance).")
        return warnings_out

    # ------------------------------------------------------------- prediction
    def _ensure_shap(self):
        model = self._ensure_model()
        with self._lock:
            if self._shap_explainer is not None:
                return self._shap_explainer
            model_type = self.feature_meta.get("model_type", "stacking")
            base = None
            if model_type == "stacking":
                base = getattr(model, "named_estimators_", {}).get("lgbm")
            elif model_type == "lightgbm":
                base = model
            if base is None:
                return None
            try:
                import shap  # lazy import: heavy dependency

                self._shap_explainer = shap.TreeExplainer(base)
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[web] SHAP unavailable: {exc}")
                self._shap_explainer = None
            return self._shap_explainer

    def _predict_order(self, f1: str, f2: str, category: str, now: datetime,
                       ignore_age: bool, explain: bool):
        row = build_prediction_row(
            f1, f2, self.states, self.cache, now, category,
            self.priors, self.feature_meta, ignore_age=ignore_age,
        )
        prob = float(self.model.predict_proba(row)[0, 1])
        shap_values = None
        explainer = self._ensure_shap() if explain else None
        if explainer is not None:
            with self._lock, warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="LightGBM binary classifier with TreeExplainer shap values output has changed",
                )
                values = explainer.shap_values(row)
            if isinstance(values, list):
                values = values[1][0]
            else:
                values = values[0]
            shap_values = np.asarray(values, dtype=float)
        return prob, shap_values

    def predict_fight(
        self,
        fighter_a: str,
        fighter_b: str,
        category: str,
        rounds: int = 3,
        ignore_age: bool = False,
        explain: bool = False,
    ) -> dict:
        if not self.loaded:
            raise ValidationError("El servicio todavía no está cargado.")
        fa = self._require_fighter(fighter_a)
        fb = self._require_fighter(fighter_b)
        if fa == fb:
            raise ValidationError("Los dos peleadores son el mismo.")
        canonical_category = canonical_weight_class(category)
        if canonical_category not in WEIGHT_CLASSES:
            raise ValidationError(
                f"Categoría desconocida: {category}. Valores: {', '.join(WEIGHT_CLASSES)}"
            )
        if rounds not in (3, 5):
            raise ValidationError("rounds debe ser 3 o 5.")

        self._ensure_model()

        now = datetime.now()
        prob_forward, shap_forward = self._predict_order(
            fa, fb, canonical_category, now, ignore_age, explain
        )
        prob_reverse, shap_reverse = self._predict_order(
            fb, fa, canonical_category, now, ignore_age, explain
        )
        prob_a = (prob_forward + (1.0 - prob_reverse)) / 2.0
        prob_b = 1.0 - prob_a
        favorite = fa if prob_a >= prob_b else fb

        summary_a = self._summary(fa)
        summary_b = self._summary(fb)
        state_a = self.states.get(fa) or make_initial_state()
        state_b = self.states.get(fb) or make_initial_state()
        composite_params = self.feature_meta.get("composite_params")
        feat_a = compute_stats_from_state(
            state_a, fa, self.cache, now, category=canonical_category,
            priors=self.priors, composite_params=composite_params,
        )
        feat_b = compute_stats_from_state(
            state_b, fb, self.cache, now, category=canonical_category,
            priors=self.priors, composite_params=composite_params,
        )

        shap_out = []
        if explain:
            shap_vector = shap_forward if prob_a >= prob_b else shap_reverse
            feature_names = self.feature_meta.get("feature_cols_final", [])
            if shap_vector is not None and len(feature_names) == len(shap_vector):
                pairs = sorted(
                    zip(feature_names, shap_vector), key=lambda item: abs(item[1]), reverse=True
                )[:8]
                for feature, value in pairs:
                    shap_out.append({
                        "feature": feature,
                        "value": round(float(value), 5),
                        "favors": favorite if value >= 0 else (fb if favorite == fa else fa),
                    })

        return {
            "fighter_a": summary_a,
            "fighter_b": summary_b,
            "category": canonical_category,
            "rounds": rounds,
            "ignore_age": bool(ignore_age),
            "prob_a": round(prob_a, 6),
            "prob_b": round(prob_b, 6),
            "favorite": favorite,
            "stats": self._comparison_sections(feat_a, feat_b, summary_a, summary_b),
            "shap": shap_out,
            "warnings": self._research_warnings([summary_a, summary_b]),
        }

    def _comparison_sections(self, feat_a: dict, feat_b: dict, summary_a: dict,
                             summary_b: dict) -> list[dict]:
        return [
            {
                "title": "Físico y récord",
                "rows": [
                    _row("Altura", summary_a["height_cm"], summary_b["height_cm"], "cm"),
                    _row("Alcance", summary_a["reach_cm"], summary_b["reach_cm"], "cm"),
                    _row("Edad", summary_a["age"], summary_b["age"], "float"),
                    _row("Guardia", summary_a["stance"], summary_b["stance"], "str"),
                    _row("Récord (desde 2012)", summary_a["record"], summary_b["record"], "record", False),
                    _row("Elo", summary_a["elo"], summary_b["elo"], "elo"),
                ],
            },
            {
                "title": "Striking",
                "rows": [
                    _row("Sig. strikes / min", feat_a.get("sig_str_landed_per_min"), feat_b.get("sig_str_landed_per_min")),
                    _row("Sig. absorbidas / min", feat_a.get("sig_str_absorbed_per_min"), feat_b.get("sig_str_absorbed_per_min")),
                    _row("Precisión significativos", _pct(feat_a.get("sig_str_accuracy")), _pct(feat_b.get("sig_str_accuracy")), "pct1"),
                    _row("Victorias por KO", _pct(feat_a.get("ko_rate")), _pct(feat_b.get("ko_rate")), "pct1"),
                    _row("Sig. decay / min", feat_a.get("decay_sig_per_min"), feat_b.get("decay_sig_per_min")),
                ],
            },
            {
                "title": "Grappling",
                "rows": [
                    _row("Derribos / 15 min", feat_a.get("td_avg_per_15min"), feat_b.get("td_avg_per_15min")),
                    _row("Precisión derribos", _pct(feat_a.get("td_accuracy")), _pct(feat_b.get("td_accuracy")), "pct1"),
                    _row("Defensa derribos", _pct(feat_a.get("td_defense")), _pct(feat_b.get("td_defense")), "pct1"),
                    _row("Intentos de sumisión / 15 min", feat_a.get("sub_att_per_15min"), feat_b.get("sub_att_per_15min")),
                    _row("Control", _pct(feat_a.get("ctrl_time_pct")), _pct(feat_b.get("ctrl_time_pct")), "pct1"),
                ],
            },
            {
                "title": "Forma y calidad de oposición",
                "rows": [
                    _row("Racha", _streak(feat_a), _streak(feat_b), "str"),
                    _row("Últimas 5", f"{feat_a.get('recent_5_wins', 0)}V-{feat_a.get('recent_5_losses', 0)}D",
                         f"{feat_b.get('recent_5_wins', 0)}V-{feat_b.get('recent_5_losses', 0)}D", "str"),
                    _row("Días desde última pelea", feat_a.get("days_since_last_fight"), feat_b.get("days_since_last_fight"), "days"),
                    _row("Elo medio rivales", feat_a.get("avg_opp_elo"), feat_b.get("avg_opp_elo"), "elo"),
                    _row("Elo medio rivales (victorias)", feat_a.get("avg_opp_elo_wins"), feat_b.get("avg_opp_elo_wins"), "elo"),
                ],
            },
            {
                "title": "Índices compuestos",
                "rows": [
                    _row("Striking", feat_a.get("striking"), feat_b.get("striking"), "float"),
                    _row("Grappling", feat_a.get("grappling"), feat_b.get("grappling"), "float"),
                    _row("Durabilidad", feat_a.get("durability"), feat_b.get("durability"), "float"),
                    _row("Momentum", feat_a.get("momentum"), feat_b.get("momentum"), "float"),
                    _row("Experiencia", feat_a.get("experience"), feat_b.get("experience"), "float"),
                ],
            },
        ]

    # ------------------------------------------------------------------ search
    def search_fighters(self, query: str = "", limit: int = 20) -> list[dict]:
        q = (query or "").strip().lower()
        if not q:
            pool = [
                r for r in self.ranking_records
                if r["total_fights"] >= 3 and r.get("division")
            ][:limit]
            return [self._search_entry(r["name"]) for r in pool]

        matches = [name for name in self.names if q in name.lower()]
        matches.sort(key=lambda n: (not n.lower().startswith(q), len(n), n.lower()))
        return [self._search_entry(name) for name in matches[:limit]]

    def _search_entry(self, name: str) -> dict:
        summary = self._summary(name)
        return {
            "name": name,
            "record": summary["record"],
            "elo": summary["elo"],
            "division": summary["division"],
            "gender": summary["gender"],
            "last_fight_date": summary["last_fight_date"],
            "has_history": summary["has_history"],
            "in_cache": summary["in_cache"],
        }

    # ------------------------------------------------------------------ events
    def list_events(self, query: str = "", limit: int = 100, offset: int = 0,
                    history: bool = False) -> dict:
        q = (query or "").strip().lower()
        items = self._event_index
        if history:
            items = [e for e in items if e["status"] == "past" and e["n_results"] > 0]
        else:
            items = [e for e in items if e["predictable"]]
        if q:
            items = [e for e in items if q in e["event_name"].lower()]
        total = len(items)
        page = items[offset:offset + limit]
        return {"total": total, "items": page}

    def _find_event(self, name: str, date: str | None = None,
                    exact: bool = False) -> tuple[str, str]:
        q = (name or "").strip().lower()
        candidates = []
        for entry in self._event_index:
            if exact:
                matches = entry["event_name"].lower() == q
            else:
                matches = q in entry["event_name"].lower()
            if matches and (date is None or entry["date"] == date):
                candidates.append(entry)
        if not candidates:
            all_events = sorted({e["event_name"] for e in self._event_index})
            suggestions = [e for e in all_events if q in e.lower()][:10]
            if not suggestions:
                from difflib import get_close_matches

                suggestions = get_close_matches(name, all_events, n=5, cutoff=0.6)
            raise NotFoundError(f"Evento no encontrado: {name}", suggestions=suggestions)
        distinct = {(e["event_name"], e["date"]) for e in candidates}
        if len(distinct) > 1:
            matches = [
                {"event_name": e["event_name"], "date": e["date"]}
                for e in candidates[:10]
            ]
            raise ConflictError(
                f"El nombre coincide con {len(distinct)} eventos; indica la fecha.",
                matches=matches,
            )
        chosen = candidates[0]
        return chosen["event_name"], chosen["date"]

    def predict_event(self, name: str, date: str | None = None,
                      exact: bool = False) -> dict:
        event_name, event_date = self._find_event(name, date, exact)
        key = (event_name, event_date)

        def compute() -> dict:
            model = self._ensure_model()
            return compute_event_predictions(
                self.fights, self.cache, model, self.feature_meta,
                event_name, event_date,
            )

        return self._cached(self._event_cache, key, ("event",) + key, compute, 30)

    def next_event(self) -> dict:
        """Predict the locally scraped upcoming card (fights without results)."""
        payload = load_upcoming_event(self.upcoming_path)
        if not payload:
            return {"available": False, "reason": "Todavía no hay un evento próximo scrapeado."}
        fights = payload.get("fights") or []
        event_date = payload.get("event_date") or ""
        if not fights or not event_date:
            return {"available": False, "reason": "Todavía no hay un evento próximo scrapeado."}
        event_name = payload.get("event_name") or ""

        def compute() -> dict:
            model = self._ensure_model()
            return compute_event_predictions(
                self.fights, self.cache, model, self.feature_meta,
                event_name, event_date, event_fights=fights,
            )

        result = self._cached(
            self._upcoming_cache,
            (event_name, event_date, payload.get("scraped_at")),
            ("upcoming", event_name, event_date),
            compute,
            2,
        )
        return {
            "available": True,
            "event": result["event"],
            "date": result["date"],
            "scraped_at": payload.get("scraped_at"),
            "n_fights": result["n_fights"],
            "predictions": result["predictions"],
            "skipped": result["skipped"],
        }

    def _cached(self, cache: OrderedDict, cache_key, inflight_key: tuple,
                factory, maxsize: int):
        """Return a cached value or compute it once per key (single-flight)."""
        with self._lock:
            cached = cache.get(cache_key)
            if cached is not None:
                cache.move_to_end(cache_key)
                return cached
            key_lock = self._inflight_locks.setdefault(inflight_key, threading.Lock())

        with key_lock:
            with self._lock:
                cached = cache.get(cache_key)
                if cached is not None:
                    cache.move_to_end(cache_key)
                    return cached
            value = factory()
            with self._lock:
                cache[cache_key] = value
                cache.move_to_end(cache_key)
                while len(cache) > maxsize:
                    cache.popitem(last=False)
            return value

    # ------------------------------------------------------------------ profile
    def fighter_profile(self, name: str) -> dict:
        canonical = self._require_fighter(name)

        def compute() -> dict:
            summary = self._summary(canonical)
            state = self.states.get(canonical) or make_initial_state()
            info = self.fighter_meta.get(canonical) or {}
            category = info.get("last_category") or "Lightweight"
            now = datetime.now()
            composite_params = self.feature_meta.get("composite_params")
            feat = compute_stats_from_state(
                state, canonical, self.cache, now, category=category,
                priors=self.priors, composite_params=composite_params,
            )

            history, _ = build_history(canonical, self.fights, cutoff=CUTOFF_DATE)
            recent = list(reversed(history[-10:]))
            elo_points = [
                {"date": row["event_date"], "elo": row["elo_after"], "delta": row["delta"],
                 "result": row["result"], "opponent": row["opponent"]}
                for row in history
            ]

            return {
                "fighter": summary,
                "division": info.get("division"),
                "gender": info.get("gender"),
                "age": summary["age"],
                "category": category,
                "stats": self._profile_sections(feat, summary),
                "elo_history": elo_points,
                "recent_fights": [
                    {
                        "date": row["event_date"],
                        "event_name": row.get("event_name", ""),
                        "category": row.get("category", ""),
                        "opponent": row["opponent"],
                        "result": row["result"],
                        "method": row.get("method", ""),
                        "round": row.get("round", 0),
                        "time": row.get("time", ""),
                        "elo_before": row["elo_before"],
                        "elo_after": row["elo_after"],
                        "delta": row["delta"],
                    }
                    for row in recent
                ],
                "warnings": self._research_warnings([summary]),
            }

        return self._cached(self._profile_cache, canonical, ("profile", canonical), compute, 50)

    def _profile_sections(self, feat: dict, summary: dict) -> list[dict]:
        return [
            {
                "title": "Físico y récord",
                "rows": [
                    {"label": "Altura", "value": _format_value(summary["height_cm"], "cm")},
                    {"label": "Alcance", "value": _format_value(summary["reach_cm"], "cm")},
                    {"label": "Edad", "value": _format_value(summary["age"], "float")},
                    {"label": "Guardia", "value": summary["stance"]},
                    {"label": "Récord (desde 2012)", "value": summary["record"]},
                    {"label": "Elo actual", "value": _format_value(summary["elo"], "elo")},
                ],
            },
            {
                "title": "Striking",
                "rows": [
                    {"label": "Sig. strikes / min", "value": _format_value(feat.get("sig_str_landed_per_min"), "float")},
                    {"label": "Sig. absorbidas / min", "value": _format_value(feat.get("sig_str_absorbed_per_min"), "float")},
                    {"label": "Precisión significativos", "value": _format_value(_pct(feat.get("sig_str_accuracy")), "pct1")},
                    {"label": "Victorias por KO", "value": _format_value(_pct(feat.get("ko_rate")), "pct1")},
                ],
            },
            {
                "title": "Grappling",
                "rows": [
                    {"label": "Derribos / 15 min", "value": _format_value(feat.get("td_avg_per_15min"), "float")},
                    {"label": "Precisión derribos", "value": _format_value(_pct(feat.get("td_accuracy")), "pct1")},
                    {"label": "Defensa derribos", "value": _format_value(_pct(feat.get("td_defense")), "pct1")},
                    {"label": "Control", "value": _format_value(_pct(feat.get("ctrl_time_pct")), "pct1")},
                ],
            },
            {
                "title": "Forma e índices",
                "rows": [
                    {"label": "Racha", "value": _streak(feat)},
                    {"label": "Últimas 5", "value": f"{feat.get('recent_5_wins', 0)}V-{feat.get('recent_5_losses', 0)}D"},
                    {"label": "Striking", "value": _format_value(feat.get("striking"), "float")},
                    {"label": "Grappling", "value": _format_value(feat.get("grappling"), "float")},
                    {"label": "Durabilidad", "value": _format_value(feat.get("durability"), "float")},
                    {"label": "Momentum", "value": _format_value(feat.get("momentum"), "float")},
                    {"label": "Experiencia", "value": _format_value(feat.get("experience"), "float")},
                ],
            },
        ]

    # ------------------------------------------------------------------ rankings
    def rankings(self, gender: str = "all", window: str = "2",
                 min_fights: int = 3) -> dict:
        if gender not in ("all", "men", "women"):
            raise ValidationError("gender debe ser all, men o women.")
        if min_fights < 1:
            raise ValidationError("min_fights debe ser >= 1.")
        if window in ("all", "todos", ""):
            window_years = None
        else:
            try:
                window_years = float(window)
            except ValueError as exc:
                raise ValidationError("window debe ser 1, 2, 3, 5 o all.") from exc
            if not math.isfinite(window_years) or window_years <= 0:
                raise ValidationError("window debe ser 1, 2, 3, 5 o all.")
        return rankings_payload(
            self.ranking_records,
            gender=gender,
            window_years=window_years,
            min_fights=min_fights,
        )

    # ------------------------------------------------------------------ info
    def model_info(self) -> dict:
        meta = self.feature_meta
        plot = self.model_path.parent / "stacking_ensemble_feature_importance.png"
        dates = [f.get("event_date") for f in self.fights if f.get("event_date")]
        calibration = meta.get("calibration") or {}
        return {
            "model": {
                "type": meta.get("model_type"),
                "n_features": len(meta.get("feature_cols_final", [])),
                "n_raw_features": len(meta.get("raw_feature_cols", [])),
                "test_roc_auc": _num(meta.get("test_roc_auc"), 4),
                "test_accuracy": _num(meta.get("test_accuracy"), 4),
                "composite_method": meta.get("composite_method"),
                "calibration": _clean(calibration),
            },
            "data": {
                "fights": len(self.fights),
                "fighters": len(self.states),
                "fighters_cache": len(self.cache),
                "events": len(self._event_index),
                "first_date": min(dates) if dates else None,
                "last_date": max(dates) if dates else None,
                "loaded_at": self.started_at,
            },
            "plot": {
                "available": plot.exists(),
                "url": "/api/model/feature-importance" if plot.exists() else None,
            },
            "warmup_ok": self.warmup_ok,
        }

    def health(self) -> dict:
        return {
            "status": "error" if self.load_error else ("ok" if self.loaded else "loading"),
            "loaded": self.loaded,
            "warmup_ok": self.warmup_ok,
            "error": self.load_error,
            "fights": len(self.fights),
            "fighters": len(self.states),
            "events": len(self._event_index),
            "model_type": self.feature_meta.get("model_type"),
            "started_at": self.started_at,
        }

    def feature_importance_path(self) -> Path | None:
        path = self.model_path.parent / "stacking_ensemble_feature_importance.png"
        return path if path.exists() else None
