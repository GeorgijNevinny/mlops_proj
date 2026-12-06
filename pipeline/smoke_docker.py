"""Проверяет запущенный контейнер и сравнивает его с локальным Registry."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from app.model import load_active_model, predict
from pipeline.smoke_api import SAMPLE, check_http, request_logs
from pipeline.train import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", help="Ожидаемая версия после выпуска или отката")
    parser.add_argument("--output", type=Path, default=Path("artifacts/docker_smoke.json"))
    args = parser.parse_args()
    model, metadata = load_active_model()
    expected_class, expected_probability = predict(model, metadata, SAMPLE)
    results = check_http()
    version = results["version"]["body"]["model_version"]
    if version != metadata["model_version"] or (args.version and args.version != version):
        raise ValueError("Unexpected deployed version")
    actual = results["predict"]["body"]
    if (actual["churn"] != expected_class or
            not math.isclose(actual["churn_probability"], expected_probability, rel_tol=1e-8, abs_tol=1e-8) or
            actual["classification_threshold"] != metadata["classification_threshold"] or
            results["version"]["body"]["mlflow_run_id"] != metadata["mlflow_run_id"]):
        raise ValueError("Container inference does not match local Registry")
    status = subprocess.check_output(["docker", "inspect", "--format", "{{.State.Status}} {{.State.Health.Status}} {{.Config.User}}",
                                      "mlops-churn-api-smoke"], text=True).strip()
    process_list = subprocess.check_output(["docker", "ps", "--filter", "name=^/mlops-churn-api-smoke$",
                                            "--format", "{{.Names}} {{.Status}} {{.Ports}}"], text=True).strip()
    image = json.loads(subprocess.check_output(["docker", "image", "inspect", "mlops-churn-api:local"], text=True))[0]
    raw_logs = subprocess.check_output(["docker", "logs", "mlops-churn-api-smoke"], stderr=subprocess.STDOUT, text=True)
    logs = request_logs(raw_logs.splitlines())
    if not any(item["request_id"] == actual["request_id"] and item.get("prediction") == expected_class for item in logs):
        raise ValueError("Container prediction log is missing")
    evidence = {"image": "mlops-churn-api:local", "architecture": image["Architecture"], "size_bytes": image["Size"],
                "container_state_health_user": status, "docker_ps": process_list, "http": results,
                "local_inference": {"churn": expected_class, "churn_probability": expected_probability,
                                    "model_version": metadata["model_version"],
                                    "classification_threshold": metadata["classification_threshold"]},
                "inference_matches": True, "tolerance": 1e-8, "request_logs": logs}
    write_json(args.output, evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
