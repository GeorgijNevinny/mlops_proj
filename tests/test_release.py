import json

import pytest

from pipeline import release


@pytest.mark.parametrize("value,expected", [
    (0.61, True), (0.60, True), (0.59, False),
    (None, False), ("0.9", False), (float("nan"), False),
    (True, False), (1.1, False),
])
def test_quality_gate(value, expected):
    assert release.check_f1(value)[0] is expected


def create_evaluation(run_id, version, f1):
    path = release.run_dir(run_id)
    path.mkdir(parents=True)
    prepared = {"execution_id": run_id, "model_version": str(version),
                "model_name": release.MODEL_NAME, "mlflow_run_id": "test-run",
                "classification_threshold": 0.6, "source_fingerprint": "test"}
    release.write_json(path / "prepare.json", prepared)
    metrics = {f"{split}_{metric}": 0.5 for split in ("validation", "test", "eval")
               for metric in ("f1", "accuracy", "precision", "recall")}
    metrics["oof_f1"] = f1
    release.write_json(path / "evaluation.json", {**prepared, "metrics": metrics})


def test_publish_block_and_preserve_existing_release(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    create_evaluation("candidate", "2", 0.64)
    assert release.validate("candidate", "2")["status"] == "PASS"
    manifest = release.publish("candidate", "2")
    create_evaluation("baseline", "1", 0.58)
    assert release.validate("baseline", "1")["status"] == "FAIL"
    with pytest.raises(ValueError, match="blocked"):
        release.publish("baseline", "1")
    assert json.loads((tmp_path / "release_manifest.json").read_text()) == manifest


def test_wrong_version_and_repeat_are_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    create_evaluation("first", "2", 0.64)
    release.validate("first", "2")
    with pytest.raises(ValueError, match="mismatch"):
        release.publish("first", "1")
    initial = release.publish("first", "2")
    create_evaluation("repeat", "2", 0.64)
    release.validate("repeat", "2")
    assert release.publish("repeat", "2") == initial
    outcome = release.load(release.run_dir("repeat") / "publish.json")
    assert outcome["status"] == "unchanged"


def test_missing_metric_fails_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    create_evaluation("missing", "2", 0.64)
    path = release.run_dir("missing") / "evaluation.json"
    evaluation = release.load(path)
    del evaluation["metrics"]["test_precision"]
    release.write_json(path, evaluation)
    assert release.validate("missing", "2")["status"] == "FAIL"


def test_nonfinite_metric_records_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    create_evaluation("invalid", "2", 0.64)
    path = release.run_dir("invalid") / "evaluation.json"
    evaluation = release.load(path)
    evaluation["metrics"]["oof_f1"] = float("nan")
    path.write_text(json.dumps(evaluation))
    result = release.validate("invalid", "2")
    assert result["status"] == "FAIL"
    assert release.load(release.run_dir("invalid") / "validation.json")["metrics"]["oof_f1"] is None
