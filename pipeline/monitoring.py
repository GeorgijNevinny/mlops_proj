"""Сводки структурированных логов и качества по отложенным меткам."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from pipeline.train import write_json

CONFIG = json.loads(Path("monitoring_config.json").read_text())


def summarize(logs):
    """Separate prediction traffic from service requests and compute latency alerts."""
    predictions = [r for r in logs if r.get("method") == "POST" and r.get("endpoint") == "/predict"]
    service = [r for r in logs if r.get("method") == "GET" and r.get("endpoint") in {"/health", "/version"}]
    successful = [r for r in predictions if 200 <= r["status_code"] < 300]
    latencies = [float(r["latency_ms"]) for r in successful if math.isfinite(float(r["latency_ms"]))]
    count_4xx = sum(400 <= r["status_code"] < 500 for r in predictions)
    count_5xx = sum(500 <= r["status_code"] < 600 for r in predictions)
    p95 = float(np.percentile(latencies, 95)) if latencies else None
    error_rate = count_5xx / len(predictions) if predictions else None
    warnings = []
    if p95 is not None and p95 > CONFIG["successful_predict_p95_max_ms"]:
        warnings.append("p95 успешных прогнозов выше учебного порога")
    if error_rate is not None and error_rate > CONFIG["predict_5xx_rate_max"]:
        warnings.append("Доля ответов 5xx выше учебного порога")
    return {"total_requests": len(logs), "service_requests": len(service),
            "predict_requests": len(predictions), "predict_success": len(successful),
            "predict_4xx": count_4xx, "predict_5xx": count_5xx, "predict_5xx_rate": error_rate,
            "successful_predict_latency_ms": {"mean": mean(latencies) if latencies else None, "p95": p95},
            "predict_requests_by_model_version": dict(Counter(r["model_version"] for r in predictions)),
            "warnings": warnings, "thresholds": CONFIG}


def quality(records):
    """Calculate classification metrics only for records with observed labels."""
    if len({r["request_id"] for r in records}) != len(records):
        raise ValueError("Duplicate request_id")
    if any(r.get("label") not in (0, 1) or r.get("prediction") not in (0, 1) for r in records):
        raise ValueError("Labels and predictions must be binary")
    if not records:
        return {"count": 0, "positive_labels": 0, "f1": None, "precision": None, "recall": None,
                "warning": "Нет истинных меток"}
    truth = [r["label"] for r in records]
    pred = [r["prediction"] for r in records]
    f1 = f1_score(truth, pred, zero_division=0)
    return {"count": len(records), "positive_labels": sum(truth), "f1": f1,
            "precision": precision_score(truth, pred, zero_division=0),
            "recall": recall_score(truth, pred, zero_division=0),
            "warning": "F1 ниже учебного порога" if f1 < CONFIG["labeled_f1_min"] else None}


def join_labels(predictions, labels):
    """Join delayed labels by request_id; retain only records with an observed label."""
    prediction_ids = [item["request_id"] for item in predictions]
    label_ids = [item["request_id"] for item in labels]
    if len(set(prediction_ids)) != len(prediction_ids) or len(set(label_ids)) != len(label_ids):
        raise ValueError("Duplicate request_id")
    lookup = {item["request_id"]: item["label"] for item in labels}
    joined = [{**item, "label": lookup[item["request_id"]]} for item in predictions if item["request_id"] in lookup]
    return joined, {"predictions_without_label": len(predictions) - len(joined),
                    "labels_without_prediction": len(set(label_ids) - set(prediction_ids))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", help="JSON-массив обезличенных логов")
    parser.add_argument("--output", default="artifacts/monitoring_summary.json")
    args = parser.parse_args()
    summary = summarize(json.loads(Path(args.logs).read_text()))
    write_json(Path(args.output), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
