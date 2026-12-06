"""Локальный учебный выпуск зарегистрированной модели без переобучения."""

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from mlflow import MlflowClient

from pipeline.config import DATA_SHA256, MIN_F1, RANDOM_STATE
from pipeline.register_mlflow import FINGERPRINT_PATHS, MODEL_NAME, configure, file_hash
from pipeline.rollback import atomic_write, record_release
from pipeline.train import write_json

ROOT = Path(".release")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_dir(run_id):
    if not run_id or len(run_id) > 250:
        raise ValueError("Invalid execution identifier")
    return ROOT / "runs" / hashlib.sha256(run_id.encode()).hexdigest()


def check_identity(payload, run_id, version):
    if payload.get("execution_id") != run_id or str(payload.get("model_version")) != str(version):
        raise ValueError("Execution or model version mismatch")


def check_f1(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        return False, "OOF F1 is missing or invalid"
    if value < MIN_F1:
        return False, f"OOF F1 {value} is below {MIN_F1}"
    return True, f"OOF F1 {value} meets {MIN_F1}"


def prepare(run_id, version):
    refs = load("artifacts/mlflow_registry.json")
    matches = [item for item in refs["runs"].values() if str(item.get("model_version")) == str(version)]
    if len(matches) != 1:
        raise ValueError("Model version is absent or ambiguous in registry references")
    info = matches[0]
    role = info["role"]
    if role not in {"baseline", "candidate", "rollback_candidate"}:
        raise ValueError("Unsupported model role")
    model_path = "artifacts/baseline.joblib" if role in {"baseline", "rollback_candidate"} else "artifacts/experiment_2/selected_model.joblib"
    extra = ["artifacts/threshold_035/metrics.json", "artifacts/threshold_035/eval_results.json"] if role == "rollback_candidate" else []
    required = [model_path, *FINGERPRINT_PATHS, *extra, "data/README.md", "artifacts/error_analysis.md"]
    for path in required:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    configure()
    client = MlflowClient()
    registered = client.get_model_version(MODEL_NAME, str(version))
    run = client.get_run(info["run_id"])
    if registered.run_id != info["run_id"] or run.info.status != "FINISHED":
        raise ValueError("Registered version does not match a completed run")
    if refs["experiment_id"] != run.info.experiment_id or refs["model_name"] != MODEL_NAME:
        raise ValueError("Experiment or registered model mismatch")
    if run.data.tags.get("role") != role or run.data.tags.get("dataset_sha256") != DATA_SHA256:
        raise ValueError("Run role or data version mismatch")
    if run.data.tags.get("features_version") != "1.0" or run.data.tags.get("eval_version") != "1.0":
        raise ValueError("Features or eval version mismatch")
    if run.data.params.get("random_state") != str(RANDOM_STATE):
        raise ValueError("Seed mismatch")
    threshold = float(run.data.params["classification_threshold"])
    if threshold != info["classification_threshold"]:
        raise ValueError("Classification threshold mismatch")
    expected = file_hash([model_path, *FINGERPRINT_PATHS, *extra], role, threshold)
    if run.data.tags.get("source_fingerprint") != expected:
        raise ValueError("Local artifacts do not match registered run fingerprint")
    artifact_paths = {item.path for item in client.list_artifacts(info["run_id"])}
    if not {"model", "evaluation", "lineage"}.issubset(artifact_paths):
        raise ValueError("Registered run is missing artifacts")
    required_artifacts = {
        "model": {"model/MLmodel", "model/artifacts"},
        "evaluation": {"evaluation/metrics_and_confusion_matrices.json", "evaluation/eval_results.json"},
        "lineage": {"lineage/model_config.json", "lineage/split_indices.json"},
    }
    for folder, expected_paths in required_artifacts.items():
        present = {item.path for item in client.list_artifacts(info["run_id"], folder)}
        if not expected_paths.issubset(present):
            raise ValueError(f"Registered run is missing required {folder} artifacts")
    path = run_dir(run_id)
    path.mkdir(parents=True, exist_ok=False)
    payload = {"execution_id": run_id, "model_name": MODEL_NAME, "model_version": str(version),
               "mlflow_run_id": info["run_id"], "role": role, "dataset_sha256": DATA_SHA256,
               "classification_threshold": threshold, "source_fingerprint": expected}
    write_json(path / "prepare.json", payload)
    return payload


def evaluate(run_id, version):
    path = run_dir(run_id)
    prepared = load(path / "prepare.json")
    check_identity(prepared, run_id, version)
    original = load("artifacts/metrics.json")
    experiment = load("artifacts/experiment_2/metrics.json")
    if original["dataset_sha256"] != DATA_SHA256 or experiment["dataset_sha256"] != DATA_SHA256:
        raise ValueError("Dataset checksum mismatch")
    if prepared["role"] == "baseline":
        metrics = original["models"]["baseline"]
        oof = experiment["configurations"]["baseline"]["f1_at_0.50"]
    elif prepared["role"] == "candidate":
        metrics = experiment["reused_holdouts_not_independent"]
        oof = experiment["configurations"]["balanced_logistic"]["best_oof_f1"]
    else:
        metrics = load("artifacts/threshold_035/metrics.json")
        oof = experiment["configurations"]["baseline"]["f1_by_threshold"]["0.35"]
        if metrics["oof_f1"] != oof or metrics["classification_threshold"] != 0.35:
            raise ValueError("Previously recorded OOF score or threshold mismatch")
    run = MlflowClient().get_run(prepared["mlflow_run_id"])
    values = {"oof_f1": oof}
    for split in ("validation", "test", "eval"):
        for key in ("f1", "accuracy", "precision", "recall"):
            values[f"{split}_{key}"] = metrics[split][key]
    for key, value in values.items():
        valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if not valid or not math.isclose(value, run.data.metrics.get(key, float("nan")), abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"Metric mismatch or invalid value: {key}")
    result = {**prepared, "metrics": values, "source": "previously_calculated"}
    write_json(path / "evaluation.json", result)
    return result


def validate(run_id, version):
    path = run_dir(run_id)
    evaluation = load(path / "evaluation.json")
    check_identity(evaluation, run_id, version)
    prepared = load(path / "prepare.json")
    check_identity(prepared, run_id, version)
    required = ["oof_f1"] + [f"{split}_{metric}" for split in ("validation", "test", "eval")
                               for metric in ("f1", "accuracy", "precision", "recall")]
    values = evaluation.get("metrics")
    if not isinstance(values, dict):
        passed, reason = False, "Metrics are missing or invalid"
    elif any(not Path(name).is_file() for name in FINGERPRINT_PATHS + [
        "artifacts/baseline.joblib" if prepared.get("role") in {"baseline", "rollback_candidate"}
        else "artifacts/experiment_2/selected_model.joblib"
    ]):
        passed, reason = False, "Required artifacts are missing"
    elif any(isinstance(values.get(key), bool) or not isinstance(values.get(key), (int, float))
             or not math.isfinite(values[key]) or not 0 <= values[key] <= 1 for key in required):
        passed, reason = False, "Required metric is missing or invalid"
    elif any(prepared.get(key) != evaluation.get(key) for key in
             ("mlflow_run_id", "model_name", "source_fingerprint", "classification_threshold")):
        passed, reason = False, "Prepared model and evaluation do not match"
    else:
        passed, reason = check_f1(values["oof_f1"])
    safe_evaluation = dict(evaluation)
    if isinstance(values, dict):
        safe_evaluation["metrics"] = {
            key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in values.items()
        }
    result = {**safe_evaluation, "status": "PASS" if passed else "FAIL", "reason": reason,
              "quality_gate_f1": MIN_F1}
    write_json(path / "validation.json", result)
    return result


def publish(run_id, version):
    path = run_dir(run_id)
    prepared = load(path / "prepare.json")
    evaluation = load(path / "evaluation.json")
    validation = load(path / "validation.json")
    for item in (prepared, evaluation, validation):
        check_identity(item, run_id, version)
    fields = ("mlflow_run_id", "model_name", "source_fingerprint", "classification_threshold")
    if any(prepared.get(k) != evaluation.get(k) or prepared.get(k) != validation.get(k) for k in fields):
        raise ValueError("Validation does not correspond to prepared model")
    if evaluation.get("metrics") != validation.get("metrics"):
        raise ValueError("Validation metrics do not match evaluation")
    passed, _ = check_f1(validation.get("metrics", {}).get("oof_f1"))
    if validation.get("status") != "PASS" or not passed:
        raise ValueError("Quality gate failed; publish blocked")
    manifest_path = ROOT / "release_manifest.json"
    release = {"model_name": MODEL_NAME, "model_version": str(version),
               "mlflow_run_id": prepared["mlflow_run_id"], "classification_threshold": prepared["classification_threshold"],
               "oof_f1": validation["metrics"]["oof_f1"], "quality_gate_f1": MIN_F1}
    previous = load(manifest_path) if manifest_path.exists() else None
    unchanged = previous is not None and all(previous.get(k) == v for k, v in release.items())
    if not unchanged:
        release["released_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write(manifest_path, release)
    else:
        release = previous
    write_json(path / "publish.json", {"execution_id": run_id, "status": "unchanged" if unchanged else "released",
                                        "manifest": release})
    record_release(release, run_id, path / "validation.json")
    return release


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "evaluate", "validate", "publish"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[1-9][0-9]*", args.version):
        parser.error("version must be a positive integer")
    configure()
    result = globals()[args.stage](args.run_id, args.version)
    print(json.dumps(result, indent=2))
    if args.stage == "validate" and result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
