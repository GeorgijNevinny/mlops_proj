"""Регистрирует существующий baseline pipeline с ранее исследованным порогом 0.35."""

import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient

from pipeline.config import DATA_SHA256, FEATURES, RANDOM_STATE
from pipeline.register_mlflow import EXAMPLE, FINGERPRINT_PATHS, MODEL_NAME, configure, file_hash, log_model
from pipeline.train import DATA, metrics, prepare, read_eval, write_json

THRESHOLD = 0.35
ROLE = "rollback_candidate"
OUTPUT = Path("artifacts/threshold_035")
FINGERPRINT = ["artifacts/baseline.joblib", *FINGERPRINT_PATHS,
               OUTPUT / "metrics.json", OUTPUT / "eval_results.json"]


def main():
    configure()
    client = MlflowClient()
    refs_path = Path("artifacts/mlflow_registry.json")
    refs = json.loads(refs_path.read_text())
    prior = refs["runs"]["baseline-logistic-regression"]
    baseline_path = Path("artifacts/baseline.joblib")
    saved_path = mlflow.artifacts.download_artifacts(f"runs:/{prior['run_id']}/model/artifacts/baseline.joblib")
    if hashlib.sha256(baseline_path.read_bytes()).digest() != hashlib.sha256(Path(saved_path).read_bytes()).digest():
        raise ValueError("Local baseline differs from registered baseline")
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Dataset checksum mismatch")
    pipe = joblib.load(baseline_path)
    experiment = json.loads(Path("artifacts/experiment_2/metrics.json").read_text())
    configuration = experiment["configurations"]["baseline"]
    if pipe.named_steps["model"].get_params() != configuration["parameters"]:
        raise ValueError("Model configuration differs from the original OOF experiment")
    params = pipe.named_steps["model"].get_params()
    if params["class_weight"] is not None or params["random_state"] != RANDOM_STATE:
        raise ValueError("Unexpected model configuration")
    original = json.loads(Path("artifacts/metrics.json").read_text())
    if pipe.named_steps["model"].get_params() != original["models"]["baseline"]["parameters"]:
        raise ValueError("Baseline configuration mismatch")
    splits = json.loads(Path("artifacts/split_indices.json").read_text())
    if splits["seed"] != RANDOM_STATE or splits["data_sha256"] != DATA_SHA256:
        raise ValueError("Split metadata mismatch")
    frame = pd.read_csv(DATA)
    x = prepare(frame)
    y = frame["Churn"].map({"No": 0, "Yes": 1})
    results = {}
    for split in ("validation", "test", "eval"):
        index = splits[split]
        probabilities = pipe.predict_proba(x.loc[index])[:, 1]
        results[split] = metrics(y.loc[index], probabilities >= THRESHOLD)
    cases = read_eval()
    probabilities = pipe.predict_proba(x.loc[splits["eval"]])[:, 1]
    predictions = [{"id": case["id"], "category": case["category"], "expected": case["expected"],
                    "prediction": int(prob >= THRESHOLD)} for case, prob in zip(cases[:16], probabilities)]
    predictions.extend({"id": case["id"], "category": "invalid", "expected": "validation_error",
                        "prediction": "validation_error"} for case in cases[16:])
    oof = configuration["f1_by_threshold"]["0.35"]
    report = {**results, "oof_f1": oof, "classification_threshold": THRESHOLD,
              "seed": RANDOM_STATE, "dataset_sha256": DATA_SHA256, "parameters": params,
              "qualification": "OOF threshold previously selected; holdouts previously viewed and not independent"}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, value in (("metrics.json", report), ("eval_results.json", predictions)):
        path = OUTPUT / filename
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError(f"Existing {path} differs; refusing to overwrite")
        if not path.exists():
            write_json(path, value)
    identity = file_hash(FINGERPRINT, ROLE, THRESHOLD)
    matches = client.search_runs([refs["experiment_id"]], filter_string=f"tags.source_fingerprint = '{identity}'")
    existing = next((r for r in matches if r.info.status == "FINISHED"), None)
    if existing is None:
        with mlflow.start_run(experiment_id=refs["experiment_id"], run_name="logistic-threshold-035",
                              tags={"mlflow.user": "local"}) as run:
            mlflow.set_tags({"role": ROLE, "dataset_sha256": DATA_SHA256, "features_version": "1.0",
                             "eval_version": "1.0", "experiment_type": "existing_model_new_threshold",
                             "source_fingerprint": identity, "quality_status": "preliminary_pass"})
            mlflow.log_params({"classification_threshold": THRESHOLD, "random_state": RANDOM_STATE,
                               "class_weight": "None", "model_type": "LogisticRegression"})
            values = {"oof_f1": oof}
            for split in ("validation", "test", "eval"):
                for key in ("f1", "accuracy", "precision", "recall"):
                    values[f"{split}_{key}"] = results[split][key]
            mlflow.log_metrics(values)
            mlflow.log_dict(report, "evaluation/metrics_and_confusion_matrices.json")
            mlflow.log_artifact(str(OUTPUT / "eval_results.json"), "evaluation")
            mlflow.log_artifact("artifacts/split_indices.json", "lineage")
            mlflow.log_dict({"features": FEATURES, "classification_threshold": THRESHOLD,
                             "random_state": RANDOM_STATE, "model_params": params}, "lineage/model_config.json")
            log_model(pipe, baseline_path, THRESHOLD)
            run_id = run.info.run_id
    else:
        run_id = existing.info.run_id
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    registered = next((v for v in versions if v.run_id == run_id), None)
    if registered is None:
        registered = client.create_model_version(MODEL_NAME, f"runs:/{run_id}/model", run_id)
    refs["runs"]["logistic-threshold-035"] = {"run_id": run_id, "role": ROLE,
                                                "classification_threshold": THRESHOLD, "oof_f1": oof,
                                                "model_version": registered.version}
    write_json(refs_path, refs)
    loaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{registered.version}")
    check = loaded.predict(EXAMPLE).iloc[0]
    expected = pipe.predict_proba(prepare(EXAMPLE))[0, 1]
    if abs(float(check["churn_probability"]) - expected) > 1e-12 or int(check["prediction"]) != int(expected >= THRESHOLD):
        raise ValueError("Registered inference differs from local pipeline")
    print(json.dumps({"run_id": run_id, "version": registered.version, "metrics": report}, indent=2))


if __name__ == "__main__":
    main()
