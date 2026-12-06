import hashlib
import json

import pytest

from pipeline import rollback
from pipeline.monitoring import join_labels, quality, summarize


def test_monitoring_excludes_health_and_distinguishes_errors():
    records = [{"method": "POST", "endpoint": "/predict", "status_code": 200,
                "latency_ms": 10.0, "model_version": "2"},
               {"method": "POST", "endpoint": "/predict", "status_code": 422,
                "latency_ms": 1.0, "model_version": "2"},
               {"method": "GET", "endpoint": "/health", "status_code": 200,
                "latency_ms": 5.0, "model_version": "2"}]
    result = summarize(records)
    assert result["predict_requests"] == 2 and result["service_requests"] == 1
    assert result["predict_4xx"] == 1 and result["predict_5xx"] == 0
    assert result["successful_predict_latency_ms"]["p95"] == 10.0
    assert result["warnings"] == []


def test_empty_and_monitoring_alerts():
    assert summarize([])["successful_predict_latency_ms"]["p95"] is None
    assert quality([])["f1"] is None
    sample = [{"method": "POST", "endpoint": "/predict", "status_code": 200,
               "latency_ms": 101.0, "model_version": "2"},
              {"method": "POST", "endpoint": "/predict", "status_code": 500,
               "latency_ms": 1.0, "model_version": "2"}]
    assert len(summarize(sample)["warnings"]) == 2
    assert quality([{"request_id": "a", "prediction": 0, "label": 1}])["warning"]


def test_join_delayed_labels():
    matched, missing = join_labels([{"request_id": "a", "prediction": 1}, {"request_id": "b", "prediction": 0}],
                                   [{"request_id": "a", "label": 1}])
    assert quality(matched)["f1"] == 1.0
    assert missing["predictions_without_label"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        join_labels([{"request_id": "a"}, {"request_id": "a"}], [])


def test_rollback_requires_history_and_preserves_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(rollback, "verify_registry", lambda manifest: None)
    target = {"model_name": "customer-churn-model", "model_version": "2", "mlflow_run_id": "old",
              "classification_threshold": 0.6, "oof_f1": 0.64, "quality_gate_f1": 0.6}
    current = {**target, "model_version": "3", "mlflow_run_id": "new"}
    (tmp_path / "release_manifest.json").write_text(json.dumps(current))
    run_dir = tmp_path / "runs" / hashlib.sha256(b"approved").hexdigest()
    run_dir.mkdir(parents=True)
    (run_dir / "validation.json").write_text(json.dumps({"status": "PASS", "execution_id": "approved",
        "model_version": "2", "mlflow_run_id": "old", "classification_threshold": 0.6,
        "metrics": {"oof_f1": 0.64}}))
    rollback.record_release(target, "approved", run_dir / "validation.json")
    before = (tmp_path / "release_manifest.json").read_bytes()
    with pytest.raises(ValueError, match="not previously published"):
        rollback.rollback("1", "test", root=tmp_path)
    assert (tmp_path / "release_manifest.json").read_bytes() == before
    def reject_registry(manifest):
        raise ValueError("registry unavailable")

    monkeypatch.setattr(rollback, "verify_registry", reject_registry)
    with pytest.raises(ValueError, match="registry unavailable"):
        rollback.rollback("2", "test", root=tmp_path)
    assert (tmp_path / "release_manifest.json").read_bytes() == before
    monkeypatch.setattr(rollback, "verify_registry", lambda manifest: None)
    event = rollback.rollback("2", "test", root=tmp_path)
    assert event["previous_version"] == "3" and event["restored_version"] == "2"
    assert json.loads((tmp_path / "release_manifest.json").read_text())["model_version"] == "2"
