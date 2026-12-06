"""Воспроизводит качество модели на ранее просмотренном test и симуляцию ухудшения."""

import json
from pathlib import Path

import mlflow
import pandas as pd

from pipeline.monitoring import join_labels, quality
from pipeline.register_mlflow import MODEL_NAME, configure
from pipeline.train import DATA, prepare, write_json


def main():
    configure()
    refs = json.loads(Path("artifacts/mlflow_registry.json").read_text())
    candidate = refs["runs"]["candidate-logistic-regression-balanced"]
    frame = pd.read_csv(DATA)
    splits = json.loads(Path("artifacts/split_indices.json").read_text())
    indices = splits["test"]
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{candidate['model_version']}")
    predictions = model.predict(prepare(frame.loc[indices]))["prediction"].tolist()
    labels = frame.loc[indices, "Churn"].map({"No": 0, "Yes": 1}).tolist()
    prediction_rows = [{"request_id": f"demo-test-{i:04d}", "model_version": str(candidate["model_version"]),
                        "prediction": int(pred)} for i, pred in enumerate(predictions)]
    label_rows = [{"request_id": f"demo-test-{i:04d}", "label": int(label)} for i, label in enumerate(labels)]
    records, matching = join_labels(prediction_rows, label_rows)
    simulation = [{**record, "prediction": 0} for record in records]
    actual = quality(records)
    simulated = quality(simulation)
    if not simulated["warning"]:
        raise ValueError("Simulation failed to trigger quality alert")
    write_json(Path("artifacts/delayed_labels.json"), records)
    write_json(Path("artifacts/quality_monitoring.json"), {"source": "previously viewed test set, not independent",
                "request_ids": "synthetic; no customer inputs", "model_version": str(candidate["model_version"]),
                "matching": matching, "actual": actual, "simulation_all_predictions_zero": simulated})
    print(json.dumps({"actual": actual, "simulation_all_predictions_zero": simulated}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
