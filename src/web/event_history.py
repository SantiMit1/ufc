"""No-lookahead predictions for a single event card.

Used both for predicting an event and for the event-history view: every fight
is predicted with the fighter state built strictly *before* the event date, so
results from that same card never leak into its own probabilities.
"""
from __future__ import annotations

import math
from datetime import datetime

from fighter_engine import build_historical_context, is_debut, predict_fight


def _log_loss(y_true: list[int], probs: list[float]) -> float | None:
    if not probs:
        return None
    eps = 1e-15
    total = 0.0
    for y, p in zip(y_true, probs):
        p = min(max(p, eps), 1.0 - eps)
        total -= math.log(p if y == 1 else 1.0 - p)
    return total / len(probs)


def _brier(y_true: list[int], probs: list[float]) -> float | None:
    if not probs:
        return None
    return sum((p - y) ** 2 for y, p in zip(y_true, probs)) / len(probs)


def compute_event_predictions(
    fights: list,
    fighters_cache: dict,
    model,
    feature_meta: dict,
    event_name: str,
    event_date: str,
    event_fights: list | None = None,
) -> dict:
    """Predict every fight of ``event_name`` on ``event_date`` without lookahead.

    ``event_fights`` lets callers predict a card that is not part of ``fights``
    (e.g. an upcoming event); the historical context is still built from
    ``fights`` so future fights never leak into the states.
    """
    event_dt = datetime.strptime(event_date, "%Y-%m-%d")
    fighter_states, priors = build_historical_context(fights, fighters_cache, event_dt)

    if event_fights is None:
        event_fights = [
            f for f in fights
            if f.get("event_name") == event_name and f.get("event_date") == event_date
        ]

    predictions: list[dict] = []
    skipped: list[dict] = []
    y_true: list[int] = []
    y_prob: list[float] = []

    for fight in event_fights:
        f1 = fight.get("fighter_1", "")
        f2 = fight.get("fighter_2", "")
        winner = fight.get("winner", "")
        base = {
            "fighter_a": f1,
            "fighter_b": f2,
            "category": fight.get("category", ""),
            "winner": winner,
            "method": fight.get("method", ""),
            "round": fight.get("round", 0),
            "time": fight.get("time", ""),
            "has_result": winner in (f1, f2),
        }
        if is_debut(f1, fighter_states, fighters_cache, event_date) or \
                is_debut(f2, fighter_states, fighters_cache, event_date):
            skipped.append({**base, "reason": "Debut UFC (0 peleas previas)"})
            continue
        state_a = fighter_states.get(f1) or {}
        state_b = fighter_states.get(f2) or {}
        if state_a.get("total_fights", 0) == 0 or state_b.get("total_fights", 0) == 0:
            skipped.append({**base, "reason": "Sin peleas previas desde 2012"})
            continue
        try:
            prob_a, prob_b = predict_fight(
                f1, f2, fight.get("category", ""), fighter_states,
                fighters_cache, model, feature_meta, event_dt, priors=priors,
            )
        except Exception as exc:  # pragma: no cover - defensive
            skipped.append({**base, "reason": f"Error de predicción: {exc}"})
            continue

        prob_a = float(prob_a)
        prob_b = float(prob_b)
        favorite = f1 if prob_a >= prob_b else f2
        correct = (favorite == winner) if base["has_result"] else None
        predictions.append({
            **base,
            "prob_a": round(prob_a, 6),
            "prob_b": round(prob_b, 6),
            "favorite": favorite,
            "correct": correct,
        })
        if base["has_result"]:
            y_true.append(1 if winner == f1 else 0)
            y_prob.append(prob_a)

    metrics = {
        "n_evaluated": len(y_true),
        "n_skipped": len(skipped),
        "accuracy": round(sum(1 for p in predictions if p["correct"] is True) / len(y_true), 4) if y_true else None,
        "log_loss": round(_log_loss(y_true, y_prob), 4) if y_true else None,
        "brier": round(_brier(y_true, y_prob), 4) if y_true else None,
    }

    return {
        "event": event_name,
        "date": event_date,
        "n_fights": len(event_fights),
        "predictions": predictions,
        "skipped": skipped,
        "metrics": metrics,
    }
