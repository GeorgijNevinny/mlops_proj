import json
import shutil
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.model import load_active_model, predict
from pipeline.register_mlflow import EXAMPLE


def test_exported_package_matches_registry(monkeypatch):
    local, metadata = load_active_model()
    expected = predict(local, metadata, EXAMPLE.iloc[0].to_dict())
    monkeypatch.setenv("MODEL_PACKAGE_PATH", ".deploy/portable")
    packaged, package_metadata = load_active_model()
    actual = predict(packaged, package_metadata, EXAMPLE.iloc[0].to_dict())
    assert actual[0] == expected[0]
    assert actual[1] == pytest.approx(expected[1])
    assert package_metadata["mlflow_run_id"] == metadata["mlflow_run_id"]


def test_tampered_package_rejected(monkeypatch, tmp_path):
    target = tmp_path / "model-package"
    shutil.copytree(".deploy/portable", target)
    manifest_path = target / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["classification_threshold"] = 0.1
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("MODEL_PACKAGE_PATH", str(target))
    with pytest.raises(ValueError, match="integrity"):
        load_active_model()


def test_blocked_baseline_is_not_loaded(monkeypatch, tmp_path):
    refs = json.loads(Path("artifacts/mlflow_registry.json").read_text())
    baseline = refs["runs"]["baseline-logistic-regression"]
    manifest = {"model_name": refs["model_name"], "model_version": baseline["model_version"],
                "mlflow_run_id": baseline["run_id"], "classification_threshold": 0.5,
                "oof_f1": baseline["oof_f1"], "quality_gate_f1": 0.6}
    path = tmp_path / "release.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setenv("RELEASE_MANIFEST_PATH", str(path))
    called = []
    monkeypatch.setattr("mlflow.pyfunc.load_model", lambda *args: called.append(True))
    with pytest.raises(ValueError, match="quality gate"):
        load_active_model()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
    assert not called
