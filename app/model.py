import json
import hashlib
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from pipeline.config import MIN_F1


def package_checksums(package):
    paths = list(package.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Symlinks are not permitted in model packages")
    return {path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths if path.is_file() and path != package / "checksums.json"}


def load_active_model():
    """Load the active registry model or a verified local deployment package."""
    package_value = os.getenv("MODEL_PACKAGE_PATH")
    package = Path(package_value) if package_value else None
    if package:
        checksums = json.loads((package / "checksums.json").read_text(encoding="utf-8"))
        if package_checksums(package) != checksums:
            raise ValueError("Model package integrity check failed")
    path = package / "release_manifest.json" if package else Path(os.getenv("RELEASE_MANIFEST_PATH", ".release/release_manifest.json"))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    name = manifest["model_name"]
    version = str(manifest["model_version"])
    run_id = manifest["mlflow_run_id"]
    threshold = manifest["classification_threshold"]
    if name != "customer-churn-model" or not re.fullmatch(r"[1-9][0-9]*", version):
        raise ValueError("Invalid release identity")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid release threshold")
    if package:
        oof_f1 = manifest.get("oof_f1")
        if mlflow.models.Model.load(str(package / "model" / "MLmodel")).run_id != run_id:
            raise ValueError("Package model run does not match manifest")
        model_uri = str(package / "model")
    else:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///.mlflow/mlflow.db"))
        client = MlflowClient()
        registered = client.get_model_version(name, version)
        run = client.get_run(run_id)
        if registered.run_id != run_id or run.info.status != "FINISHED":
            raise ValueError("Release does not match registered run")
        oof_f1 = run.data.metrics.get("oof_f1")
        if float(run.data.params["classification_threshold"]) != threshold:
            raise ValueError("Run threshold mismatch")
        model_uri = f"models:/{name}/{version}"
    if (isinstance(oof_f1, bool) or not isinstance(oof_f1, (int, float)) or not math.isfinite(oof_f1) or oof_f1 < MIN_F1
            or manifest.get("oof_f1") != oof_f1 or manifest.get("quality_gate_f1") != MIN_F1):
        raise ValueError("Release has not passed the quality gate")
    model = mlflow.pyfunc.load_model(model_uri)
    if model.unwrap_python_model().threshold != threshold:
        raise ValueError("Model threshold mismatch")
    commit = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True) if shutil.which("git") else None
    metadata = {"model_name": name, "model_version": version, "mlflow_run_id": run_id,
                "classification_threshold": threshold, "api_version": "1.0.0",
                "git_commit": commit.stdout.strip() if commit and commit.returncode == 0 else None}
    return model, metadata


def predict(model, metadata, data):
    result = model.predict(pd.DataFrame([data])).iloc[0]
    probability = float(result["churn_probability"])
    churn = int(result["prediction"])
    if not math.isfinite(probability) or not 0 <= probability <= 1 or churn not in (0, 1):
        raise ValueError("Invalid model output")
    if churn != int(probability >= metadata["classification_threshold"]):
        raise ValueError("Model output and threshold disagree")
    return churn, probability
