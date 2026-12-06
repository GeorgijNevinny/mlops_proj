"""Учебная история выпусков и ручной откат на подтверждённую версию."""

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from pipeline.config import MIN_F1
from pipeline.register_mlflow import MODEL_NAME, configure
from pipeline.train import write_json


def atomic_write(path, data):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, data)
    os.replace(temporary, path)


def record_release(manifest, execution_id, validation_path):
    """Record only a release that has a matching successful validation."""
    validation = json.loads(validation_path.read_text())
    if (validation.get("status") != "PASS" or validation.get("execution_id") != execution_id
            or str(validation.get("model_version")) != str(manifest["model_version"])
            or validation.get("mlflow_run_id") != manifest["mlflow_run_id"]
            or validation.get("metrics", {}).get("oof_f1") != manifest["oof_f1"]
            or manifest["oof_f1"] < MIN_F1):
        raise ValueError("Release has no matching successful validation")
    root = validation_path.parent.parent.parent
    path = root / "history.json"
    history = json.loads(path.read_text()) if path.exists() else {"releases": [], "rollbacks": []}
    if not any(item["manifest"] == manifest for item in history["releases"]):
        history["releases"].append({"manifest": manifest, "execution_id": execution_id})
        atomic_write(path, history)


def verify_registry(manifest):
    configure()
    client = MlflowClient()
    if manifest.get("model_name") != MODEL_NAME:
        raise ValueError("Unknown model")
    version = client.get_model_version(MODEL_NAME, str(manifest["model_version"]))
    run = client.get_run(manifest["mlflow_run_id"])
    score = run.data.metrics.get("oof_f1")
    if (version.run_id != manifest["mlflow_run_id"] or run.info.status != "FINISHED"
            or score is None or not math.isfinite(score) or score < MIN_F1 or score != manifest.get("oof_f1")
            or manifest.get("quality_gate_f1") != MIN_F1
            or float(run.data.params["classification_threshold"]) != manifest.get("classification_threshold")):
        raise ValueError("Registry, run or quality gate mismatch")


def rollback(version, reason, root=Path(".release")):
    """Restore a previously published and still eligible version."""
    if not reason.strip() or len(reason) > 200:
        raise ValueError("A concise rollback reason is required")
    history_path = root / "history.json"
    history = json.loads(history_path.read_text())
    previous = json.loads((root / "release_manifest.json").read_text())
    candidates = [entry for entry in history["releases"] if str(entry["manifest"]["model_version"]) == str(version)]
    if not candidates:
        raise ValueError("Version was not previously published")
    entry = candidates[-1]
    restored = dict(entry["manifest"])
    validation_path = root / "runs" / hashlib.sha256(entry["execution_id"].encode()).hexdigest() / "validation.json"
    validation = json.loads(validation_path.read_text())
    if (validation.get("status") != "PASS" or validation.get("execution_id") != entry["execution_id"]
            or str(validation.get("model_version")) != str(version)
            or validation.get("classification_threshold") != restored["classification_threshold"]
            or validation.get("mlflow_run_id") != restored["mlflow_run_id"]
            or validation.get("metrics", {}).get("oof_f1") != restored["oof_f1"]):
        raise ValueError("Historical validation is missing or inconsistent")
    verify_registry(restored)
    timestamp = datetime.now(timezone.utc).isoformat()
    event = {"previous_version": str(previous["model_version"]), "restored_version": str(version),
             "reason": reason, "timestamp_utc": timestamp, "restored_run_id": restored["mlflow_run_id"]}
    restored["rollback"] = event
    atomic_write(root / "release_manifest.json", restored)
    history["rollbacks"].append(event)
    atomic_write(history_path, history)
    return event


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    try:
        event = rollback(args.version, args.reason)
    except (ValueError, FileNotFoundError, mlflow.exceptions.MlflowException):
        parser.exit(1, "Rollback blocked: version is unavailable or not eligible.\n")
    print(json.dumps(event, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
