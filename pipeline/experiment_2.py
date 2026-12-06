"""Сравнение моделей по OOF-прогнозам исходной обучающей выборки."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from pipeline.config import DATA_SHA256, MIN_F1, RANDOM_STATE, TARGET
from pipeline.train import DATA, metrics, model, prepare, read_eval, validate_input, write_json


def predict(bundle, features):
    """Apply the threshold stored with the fitted pipeline."""
    probability = bundle["pipeline"].predict_proba(prepare(features))[:, 1]
    return (probability >= bundle["threshold"]).astype(int)


def main():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Invalid dataset SHA-256")
    raw = pd.read_csv(DATA)
    splits = json.loads(Path("artifacts/split_indices.json").read_text())
    if splits["data_sha256"] != DATA_SHA256 or splits["seed"] != RANDOM_STATE:
        raise ValueError("Split metadata does not match the dataset or seed")
    x = prepare(raw)
    y = raw[TARGET].map({"No": 0, "Yes": 1})
    train = splits["train"]
    fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    classifiers = {
        "baseline": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "original_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=1, random_state=RANDOM_STATE
        ),
        "balanced_logistic": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "balanced_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=1,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
    }
    thresholds = np.arange(20, 61, 5) / 100
    results = {}
    for name, classifier in classifiers.items():
        probabilities = cross_val_predict(
            model(classifier), x.loc[train], y.loc[train], cv=fold,
            method="predict_proba", n_jobs=1
        )[:, 1]
        scores = {f"{threshold:.2f}": f1_score(y.loc[train], probabilities >= threshold)
                  for threshold in thresholds}
        best_threshold = max(scores, key=lambda threshold: (scores[threshold], float(threshold)))
        results[name] = {
            "f1_by_threshold": scores,
            "f1_at_0.50": scores["0.50"],
            "best_threshold": float(best_threshold),
            "best_oof_f1": scores[best_threshold],
            "parameters": classifier.get_params(),
        }
    logistic = results["balanced_logistic"]["best_oof_f1"]
    forest = results["balanced_forest"]["best_oof_f1"]
    chosen = "balanced_logistic" if logistic >= forest - 0.005 else "balanced_forest"
    best = results[chosen]
    improved = best["best_oof_f1"] > results["baseline"]["f1_at_0.50"]
    gate = improved and best["best_oof_f1"] >= MIN_F1
    fitted = model(classifiers[chosen]).fit(x.loc[train], y.loc[train])
    bundle = {"pipeline": fitted, "threshold": best["best_threshold"]}
    holdout = {}
    for name in ("validation", "test", "eval"):
        indices = splits[name]
        holdout[name] = metrics(y.loc[indices], predict(bundle, x.loc[indices]))
    cases = read_eval()
    eval_predictions = []
    for case in cases:
        valid = validate_input(case["input"])
        prediction = int(predict(bundle, pd.DataFrame([case["input"]]))[0]) if valid else "validation_error"
        eval_predictions.append({"id": case["id"], "category": case["category"],
                                 "expected": case["expected"], "prediction": prediction})
    output = Path("artifacts/experiment_2")
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output / "selected_model.joblib")
    write_json(output / "eval_results.json", eval_predictions)
    write_json(output / "metrics.json", {
        "dataset_sha256": DATA_SHA256, "seed": RANDOM_STATE, "folds": 5,
        "threshold_selection": "pooled OOF F1", "min_f1": MIN_F1,
        "baseline_oof_f1_at_0.50": results["baseline"]["f1_at_0.50"],
        "configurations": results, "selected": chosen, "classification_threshold": best["best_threshold"],
        "improved_over_baseline": improved, "oof_quality_gate_pass": gate,
        "reused_holdouts_not_independent": holdout,
    })
    print(json.dumps({"selected": chosen, "threshold": best["best_threshold"], "oof_f1": best["best_oof_f1"],
                      "gate_pass": gate, "holdout": holdout}, indent=2))


if __name__ == "__main__":
    main()
