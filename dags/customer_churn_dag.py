"""Локальный учебный выпуск модели по ранее рассчитанным метрикам."""

import shlex
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

project = Path(__file__).resolve().parent.parent
python = shlex.quote(str(project / ".venv/bin/python"))
directory = shlex.quote(str(project))

with DAG(
    dag_id="customer_churn_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
) as dag:
    tasks = []
    for stage in ("prepare", "evaluate", "validate", "publish"):
        tasks.append(BashOperator(
            task_id=stage,
            bash_command=(f"cd {directory} && {python} -m pipeline.release {stage} "
                          '--run-id "$PIPELINE_RUN_ID" --version "$MODEL_VERSION"'),
            env={"PIPELINE_RUN_ID": "{{ dag_run.run_id }}",
                 "MODEL_VERSION": "{{ dag_run.conf.get('model_version', '') }}"},
            append_env=True,
        ))
    for previous, following in zip(tasks, tasks[1:]):
        previous >> following
