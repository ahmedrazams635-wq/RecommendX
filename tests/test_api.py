"""API endpoint tests.

NOTE: these require `fastapi` and `httpx`, which could not be installed in
the sandbox this project was built in (no network/package-registry access
was available -- see README "Limitations"). pytest.importorskip means these
tests are cleanly SKIPPED rather than failing when those packages are
absent, and will run for real once installed (`pip install -r
requirements.txt`).
"""

from __future__ import annotations

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint_reports_status(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body


def test_model_info_endpoint(client):
    response = client.get("/model/info")
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        body = response.json()
        assert "selected_model_name" in body


def test_recommend_endpoint_known_user(client):
    health = client.get("/health").json()
    if not health["model_loaded"]:
        pytest.skip("Model artifact not available in this environment.")
    result = client.get("/recommend/1", params={"top_k": 5})
    assert result.status_code == 200
    body = result.json()
    assert len(body["recommendations"]) <= 5


def test_recommend_endpoint_unknown_user_returns_404(client):
    health = client.get("/health").json()
    if not health["model_loaded"]:
        pytest.skip("Model artifact not available in this environment.")
    result = client.get("/recommend/999999")
    assert result.status_code == 404


def test_recommend_endpoint_invalid_top_k_returns_422(client):
    result = client.get("/recommend/1", params={"top_k": 999})
    assert result.status_code == 422


def test_similar_endpoint_known_movie(client):
    health = client.get("/health").json()
    if not health["model_loaded"]:
        pytest.skip("Model artifact not available in this environment.")
    result = client.get("/similar/1", params={"top_n": 5})
    assert result.status_code == 200
    body = result.json()
    assert len(body["similar_movies"]) <= 5


def test_similar_endpoint_unknown_movie_returns_404(client):
    health = client.get("/health").json()
    if not health["model_loaded"]:
        pytest.skip("Model artifact not available in this environment.")
    result = client.get("/similar/999999")
    assert result.status_code == 404
