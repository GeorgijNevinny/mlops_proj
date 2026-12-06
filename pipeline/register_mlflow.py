"""Регистрирует ранее обученные модели и метрики без повторного обучения."""

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from pipeline.config import DATA_SHA256, FEATURES, MIN_F1, RANDOM_STATE, SAMPLE
from pipeline.mlflow_model import ChurnModel
from pipeline.train import prepare, write_json

EXPERIMENT = "customer-churn"
MODEL_NAME = "customer-churn-model"
EXAMPLE = pd.DataFrame([SAMPLE])
FINGERPRINT_PATHS = ["artifacts/metrics.json", "artifacts/experiment_2/metrics.json",
                     "artifacts/split_indices.json", "artifacts/eval_results.json",
                     "artifacts/experiment_2/eval_results.json", "pipeline/mlflow_model.py"]


def log_model(pipeline, model_path, threshold):
    probabilities = pipeline.predict_proba(prepare(EXAMPLE))[:, 1]
    output = pd.DataFrame({"churn_probability": probabilities, "prediction": (probabilities >= threshold).astype(int)})
    mlflow.pyfunc.log_model(
        artifact_path="model", python_model=ChurnModel(threshold), artifacts={"pipeline": str(model_path)},
        code_path=["pipeline"], input_example=EXAMPLE, signature=infer_signature(EXAMPLE, output),
        pip_requirements=["mlflow==2.22.4", "pandas==2.3.3", "numpy==2.2.6",
                          "scikit-learn==1.7.2", "joblib==1.5.2", "scipy==1.17.1"],
    )


def configure():
    """Set local defaults; environment variables override the locations."""
    Path(".mlflow").mkdir(exist_ok=True)
    tracking = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///.mlflow/mlflow.db")
    artifact_root = os.getenv("MLFLOW_ARTIFACT_ROOT", Path(".mlflow/artifacts").resolve().as_uri())
    mlflow.set_tracking_uri(tracking)
    return artifact_root


def file_hash(paths, role, threshold):
    digest = hashlib.sha256(f"{role}:{threshold}:v1".encode())
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def git_commit():
    result = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "not_available"


def main():
    artifact_root = configure()
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(EXPERIMENT, artifact_location=artifact_root)
    else:
        experiment_id = experiment.experiment_id
    original = json.loads(Path("artifacts/metrics.json").read_text())
    updated = json.loads(Path("artifacts/experiment_2/metrics.json").read_text())
    refs_path = Path("artifacts/mlflow_registry.json")
    previous_refs = json.loads(refs_path.read_text()) if refs_path.exists() else {}
    if updated["selected"] != "balanced_logistic" or updated["classification_threshold"] != 0.60:
        raise ValueError("Candidate artifact does not match the fixed model and threshold")
    splits = original["split_sizes"]
    specs = [
        ("baseline-logistic-regression", "baseline", "artifacts/baseline.joblib", 0.5,
         original["models"]["baseline"], updated["configurations"]["baseline"]["f1_at_0.50"]),
        ("candidate-logistic-regression-balanced", "candidate", "artifacts/experiment_2/selected_model.joblib", 0.6,
         {**updated["reused_holdouts_not_independent"], "parameters": updated["configurations"]["balanced_logistic"]["parameters"]},
         updated["configurations"]["balanced_logistic"]["best_oof_f1"]),
        ("alternative-random-forest", "alternative", "artifacts/candidate.joblib", 0.5,
         original["models"]["candidate"], updated["configurations"]["original_forest"]["f1_at_0.50"]),
    ]
    refs = {"experiment_name": EXPERIMENT, "experiment_id": experiment_id,
            "model_name": MODEL_NAME, "runs": {}}
    for name, role, model_path, threshold, results, oof in specs:
        identity = file_hash([model_path, *FINGERPRINT_PATHS], role, threshold)
        matches = client.search_runs([experiment_id], filter_string=f"tags.source_fingerprint = '{identity}'")
        run = next((item for item in matches if item.info.status == "FINISHED"), None)
        if run is None:
            with mlflow.start_run(experiment_id=experiment_id, run_name=name,
                                  tags={"mlflow.user": "local"}) as active:
                mlflow.set_tags({"role": role, "dataset_sha256": DATA_SHA256, "features_version": "1.0",
                                 "eval_version": "1.0", "python_version": platform.python_version(),
                                 "sklearn_version": sklearn.__version__, "experiment_type": "existing_experiment_registration",
                                 "quality_status": "preliminary_pass" if oof >= MIN_F1 else "blocked",
                                 "git_commit": git_commit(), "source_fingerprint": identity})
                params = {"model_name": name, "model_type": "RandomForestClassifier" if role == "alternative" else "LogisticRegression",
                          "random_state": RANDOM_STATE, "classification_threshold": threshold,
                          "feature_count": len(FEATURES), "quality_gate_f1": MIN_F1, **splits}
                params.update({f"model_{k}": str(v) for k, v in results["parameters"].items()})
                mlflow.log_params(params)
                values = {"oof_f1": oof}
                for split in ("validation", "test", "eval"):
                    for metric in ("f1", "accuracy", "precision", "recall"):
                        values[f"{split}_{metric}"] = results[split][metric]
                mlflow.log_metrics(values)
                mlflow.log_dict(results, "evaluation/metrics_and_confusion_matrices.json")
                mlflow.log_dict({"features": FEATURES, "model_params": results["parameters"],
                                 "classification_threshold": threshold, "random_state": RANDOM_STATE}, "lineage/model_config.json")
                for path in ("artifacts/split_indices.json", "data/README.md", "artifacts/error_analysis.md"):
                    mlflow.log_artifact(path, "lineage")
                eval_path = "artifacts/experiment_2/eval_results.json" if role == "candidate" else "artifacts/eval_results.json"
                mlflow.log_artifact(eval_path, "evaluation")
                saved = joblib.load(model_path)
                pipeline = saved["pipeline"] if isinstance(saved, dict) else saved
                log_model(pipeline, model_path, threshold)
                run_id = active.info.run_id
        else:
            run_id = run.info.run_id
        info = {"run_id": run_id, "role": role, "classification_threshold": threshold, "oof_f1": oof}
        if role in ("baseline", "candidate"):
            try:
                client.get_registered_model(MODEL_NAME)
            except mlflow.exceptions.MlflowException as error:
                if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
                client.create_registered_model(MODEL_NAME)
            versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
            existing = next((version for version in versions if version.run_id == run_id), None)
            version = existing or client.create_model_version(MODEL_NAME, f"runs:/{run_id}/model", run_id)
            info["model_version"] = version.version
        refs["runs"][name] = info
    for name, info in previous_refs.get("runs", {}).items():
        if name in refs["runs"] or "model_version" not in info:
            continue
        try:
            version = client.get_model_version(MODEL_NAME, str(info["model_version"]))
            run = client.get_run(info["run_id"])
            if version.run_id == info["run_id"] and run.info.experiment_id == experiment_id:
                refs["runs"][name] = info
        except mlflow.exceptions.MlflowException:
            pass
    write_json(refs_path, refs)
    print(json.dumps(refs, indent=2))


if __name__ == "__main__":
    main()
