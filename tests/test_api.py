import json
import logging

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as service
from pipeline.register_mlflow import EXAMPLE


@pytest.fixture
def client():
    with TestClient(service.app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def customer():
    return EXAMPLE.iloc[0].to_dict()


def test_health_version_and_real_inference(client, customer):
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ready"
    version = client.get("/version")
    assert version.status_code == 200
    assert version.json()["model_name"] == "customer-churn-model"
    result = client.post("/predict", json=customer)
    assert result.status_code == 200
    body = result.json()
    actual = service.app.state.model.predict(pd.DataFrame([customer])).iloc[0]
    assert body["churn"] == int(actual["prediction"])
    assert body["churn_probability"] == pytest.approx(actual["churn_probability"])
    assert body["classification_threshold"] == version.json()["classification_threshold"]
    assert body["churn"] == int(body["churn_probability"] >= body["classification_threshold"])
    assert body["model_version"] == version.json()["model_version"]
    assert body["request_id"] == result.headers["x-request-id"]
    assert set(body) == {"churn", "churn_probability", "classification_threshold", "model_version", "request_id"}


@pytest.mark.parametrize("changes,remove", [
    ({}, "tenure"), ({"tenure": "bad"}, None), ({"tenure": -1}, None),
    ({"tenure": 73}, None), ({"Contract": "invalid"}, None),
    ({"MonthlyCharges": True}, None), ({"secret": "do-not-log"}, None),
    ({"Contract": "<script>alert(1)</script>"}, None),
    ({"TotalCharges": ""}, None),
])
def test_invalid_input_never_calls_model(client, customer, changes, remove, monkeypatch):
    customer.update(changes)
    if remove:
        customer.pop(remove)
    called = []
    monkeypatch.setattr(service, "predict", lambda *args: called.append(True))
    response = client.post("/predict", json=customer)
    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid request"
    assert "do-not-log" not in response.text
    assert called == []


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_rejected(client, customer, number, monkeypatch):
    called = []
    monkeypatch.setattr(service, "predict", lambda *args: called.append(True))
    body = json.dumps(customer).replace('"MonthlyCharges": 55.0', '"MonthlyCharges": ' + number)
    response = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert called == []


def test_total_charges_optional(client, customer):
    customer.pop("TotalCharges")
    assert client.post("/predict", json=customer).status_code == 200
    customer["TotalCharges"] = None
    assert client.post("/predict", json=customer).status_code == 200


def test_large_request_blocked_without_model(client, monkeypatch):
    called = []
    monkeypatch.setattr(service, "predict", lambda *args: called.append(True))
    response = client.post("/predict", content=b"x" * (service.MAX_BYTES + 1))
    assert response.status_code == 413 and not called


def test_missing_manifest_is_not_ready(monkeypatch, tmp_path, customer):
    monkeypatch.setenv("RELEASE_MANIFEST_PATH", str(tmp_path / "missing.json"))
    with TestClient(service.app, raise_server_exceptions=False) as test_client:
        assert test_client.get("/health").status_code == 503
        assert test_client.get("/version").status_code == 503
        assert test_client.post("/predict", json=customer).status_code == 503


def test_request_log_is_correlated_and_sanitized(client, customer):
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(json.loads(record.getMessage()))

    handler = Capture()
    service.logger.addHandler(handler)
    try:
        response = client.post("/predict", json={**customer, "secret": "unique-secret-value"})
    finally:
        service.logger.removeHandler(handler)
    assert response.status_code == 422
    entry = records[-1]
    assert entry["request_id"] == response.json()["request_id"] == response.headers["x-request-id"]
    assert entry["endpoint"] == "/predict" and entry["status_code"] == 422
    assert "unique-secret-value" not in json.dumps(entry)
    assert "MonthlyCharges" not in json.dumps(entry)


def test_failed_inference_marks_service_unready(client, customer, monkeypatch):
    def broken(*args):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(service, "predict", broken)
    response = client.post("/predict", json=customer)
    assert response.status_code == 503
    assert "secret" not in response.text
    assert client.get("/health").status_code == 503


def test_manifest_changes_do_not_change_loaded_version(monkeypatch, tmp_path):
    original = json.loads(open(".release/release_manifest.json").read())
    path = tmp_path / "release.json"
    path.write_text(json.dumps(original))
    monkeypatch.setenv("RELEASE_MANIFEST_PATH", str(path))
    with TestClient(service.app, raise_server_exceptions=False) as test_client:
        initial = test_client.get("/version").json()
        path.write_text("{}")
        assert test_client.get("/version").json()["model_version"] == initial["model_version"]

