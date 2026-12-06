"""Запускает четыре локальных DAG-сценария и сохраняет проверяемые результаты."""

import hashlib
import json
import os
import sqlite3
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pipeline.release import run_dir
from pipeline.train import write_json


def manifest_hash():
    path = Path(".release/release_manifest.json")
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def main():
    project = Path.cwd()
    environment = os.environ.copy()
    environment.update({"AIRFLOW_HOME": str(project / ".airflow"),
                        "AIRFLOW__CORE__DAGS_FOLDER": str(project / "dags"),
                        "AIRFLOW__CORE__LOAD_EXAMPLES": "False",
                        "AIRFLOW__CORE__EXECUTOR": "SequentialExecutor"})
    refs = json.loads(Path("artifacts/mlflow_registry.json").read_text())
    baseline = refs["runs"]["baseline-logistic-regression"]["model_version"]
    candidate = refs["runs"]["candidate-logistic-regression-balanced"]["model_version"]
    log_dir = Path(".airflow/scenario_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).replace(microsecond=0)
    evidence = []
    for offset, (scenario, version) in enumerate((("A", baseline), ("B", candidate),
                                                   ("C", candidate), ("D", baseline))):
        date = (timestamp + timedelta(seconds=offset)).isoformat()
        run_id = f"manual__{date}"
        before = manifest_hash()
        with (log_dir / f"{hashlib.sha256(run_id.encode()).hexdigest()}.log").open("w") as log:
            process = subprocess.run([str(project / ".venv-airflow/bin/airflow"), "dags", "test",
                                      "customer_churn_pipeline", date, "-c",
                                      json.dumps({"model_version": str(version)})],
                                     env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
        with sqlite3.connect(".airflow/airflow.db") as connection:
            dag_row = connection.execute("SELECT state FROM dag_run WHERE dag_id=? AND run_id=?",
                                         ("customer_churn_pipeline", run_id)).fetchone()
            tasks = dict(connection.execute("SELECT task_id, state FROM task_instance WHERE dag_id=? AND run_id=?",
                                            ("customer_churn_pipeline", run_id)).fetchall())
        if dag_row is None:
            raise RuntimeError(f"Airflow did not record scenario {scenario}")
        expected = {"prepare": "success", "evaluate": "success",
                    "validate": "failed" if scenario in ("A", "D") else "success",
                    "publish": "upstream_failed" if scenario in ("A", "D") else "success"}
        if tasks != expected or dag_row[0] != ("failed" if scenario in ("A", "D") else "success"):
            raise RuntimeError(f"Unexpected Airflow states in scenario {scenario}: {tasks}")
        after = manifest_hash()
        if scenario in ("A", "C", "D") and before != after:
            raise RuntimeError(f"Unexpected manifest change in scenario {scenario}")
        output = json.loads((run_dir(run_id) / "validation.json").read_text())
        evidence.append({"scenario": scenario, "dag_run_id": run_id, "version": str(version),
                         "dag_state": dag_row[0], "tasks": tasks, "exit_code": process.returncode,
                         "validation_status": output["status"], "reason": output["reason"],
                         "manifest_sha256_before": before, "manifest_sha256_after": after,
                         "publish_status": (json.loads((run_dir(run_id) / "publish.json").read_text())["status"]
                                            if tasks["publish"] == "success" else "not_executed")})
        print(f"{scenario}: {dag_row[0]}, {tasks}, publish={evidence[-1]['publish_status']}", flush=True)
    write_json(Path("artifacts/airflow_checks.json"), {"dag_id": "customer_churn_pipeline", "scenarios": evidence,
               "manifest": json.loads(Path(".release/release_manifest.json").read_text())})


if __name__ == "__main__":
    main()
