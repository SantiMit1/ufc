"""Smoke tests for the web API (requires the trained model and data artifacts)."""
from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from fighter_engine import predict_fight as engine_predict_fight
from web.app import create_app


@pytest.fixture(scope="session")
def client():
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["loaded"] is True
    assert body["fights"] > 0
    assert body["model_type"] == "stacking"


def test_search_fighters(client: TestClient):
    response = client.get("/api/fighters", params={"q": "jon jones", "limit": 10})
    assert response.status_code == 200
    names = [item["name"] for item in response.json()["items"]]
    assert "Jon Jones" in names


def test_prediction_matches_engine(client: TestClient):
    response = client.post(
        "/api/predict/fight",
        json={
            "fighter_a": "Islam Makhachev",
            "fighter_b": "Charles Oliveira",
            "weight_class": "Lightweight",
            "rounds": 3,
            "ignore_age": False,
            "explain": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert abs(body["prob_a"] + body["prob_b"] - 1.0) < 1e-9
    assert body["favorite"] in (body["fighter_a"]["name"], body["fighter_b"]["name"])
    assert body["shap"], "expected SHAP explanation"

    service = client.app.state.service
    direct_prob, _ = engine_predict_fight(
        "Islam Makhachev",
        "Charles Oliveira",
        "Lightweight",
        service.states,
        service.cache,
        service.model,
        service.feature_meta,
        datetime.now(),
        priors=service.priors,
    )
    assert abs(float(direct_prob) - body["prob_a"]) < 1e-6


def test_errors(client: TestClient):
    unknown = client.post(
        "/api/predict/fight",
        json={"fighter_a": "Nobody Here", "fighter_b": "Jon Jones", "weight_class": "Lightweight"},
    )
    assert unknown.status_code == 404
    assert "suggestions" in unknown.json()

    same = client.post(
        "/api/predict/fight",
        json={"fighter_a": "Jon Jones", "fighter_b": "Jon Jones", "weight_class": "Lightweight"},
    )
    assert same.status_code == 400


def test_rankings(client: TestClient):
    response = client.get("/api/rankings", params={"gender": "all", "window": "2", "min_fights": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["counts"]["eligible"] > 0
    for division in body["divisions"]:
        assert division["entries"]
        assert all(entry["division"] == division["name"] for entry in division["entries"])
    assert all(
        entry["gender"] == "men" for entry in body["p4p"]["men"]
    )
    assert all(
        entry["gender"] == "women" for entry in body["p4p"]["women"]
    )

    for bad_window in ("nan", "inf", "-1", "abc"):
        assert client.get("/api/rankings", params={"window": bad_window}).status_code == 400


def test_event_history(client: TestClient):
    history = client.get("/api/events/history", params={"limit": 1})
    assert history.status_code == 200
    items = history.json()["items"]
    assert items

    detail = client.get(
        "/api/events/history/detail",
        params={"event": items[0]["event_name"], "date": items[0]["date"]},
    )
    assert detail.status_code == 200
    body = detail.json()
    assert body["n_fights"] > 0
    assert body["metrics"]["n_evaluated"] >= 0
    for prediction in body["predictions"]:
        assert abs(prediction["prob_a"] + prediction["prob_b"] - 1.0) < 1e-9


def test_event_history_skips_fighters_without_post2012_state(client: TestClient):
    detail = client.get(
        "/api/events/history/detail",
        params={"event": "UFC 178: Johnson vs Cariaso", "date": "2014-09-27"},
    )
    assert detail.status_code == 200
    skipped = detail.json()["skipped"]
    reasons = {item["reason"] for item in skipped}
    assert "Sin peleas previas desde 2012" in reasons
    assert any(
        item["fighter_a"] == "Dominick Cruz" or item["fighter_b"] == "Dominick Cruz"
        for item in skipped
    )


def test_static_files_and_api_404(client: TestClient):
    from config import BASE_DIR

    favicon = BASE_DIR / "frontend" / "dist" / "favicon.svg"
    if not favicon.exists():
        pytest.skip("frontend dist not built")
    response = client.get("/favicon.svg")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg")
    assert client.get("/api").status_code == 404


def test_fighter_profile(client: TestClient):
    response = client.get("/api/fighter", params={"name": "Jon Jones"})
    assert response.status_code == 200
    body = response.json()
    assert body["fighter"]["name"] == "Jon Jones"
    assert body["elo_history"]
    assert body["recent_fights"]


def test_model_info(client: TestClient):
    response = client.get("/api/model")
    assert response.status_code == 200
    body = response.json()
    assert body["model"]["type"] == "stacking"
    assert body["data"]["fights"] > 0
