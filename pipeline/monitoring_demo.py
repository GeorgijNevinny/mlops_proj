"""Последовательные HTTP-запросы к уже запущенному локальному контейнеру."""

import json
import subprocess
import time
from pathlib import Path
from urllib.error import URLError

from pipeline.monitoring import summarize
from pipeline.smoke_api import request, request_logs
from pipeline.train import write_json

CONTAINER = "churn-monitoring-demo"


def main():
    for _ in range(60):
        try:
            health = request("/health")
            if health["status_code"] == 200 and health["body"]["status"] == "ready":
                break
        except (URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.5)
    else:
        raise RuntimeError("Container did not become ready")
    version = request("/version")["body"]
    if version["model_version"] != "2":
        raise ValueError("Monitoring demo requires the original active version")
    first_size = None
    for i in range(50):
        customer = {"tenure": (i * 3) % 73, "MonthlyCharges": round(20.0 + i * 1.4, 2),
                    "TotalCharges": None if i % 9 == 0 else round((i * 3 % 73) * (20.0 + i * 1.4), 2),
                    "Contract": ("Month-to-month", "One year", "Two year")[i % 3],
                    "InternetService": ("DSL", "Fiber optic", "No")[i % 3],
                    "PaymentMethod": ("Mailed check", "Electronic check", "Credit card (automatic)")[i % 3],
                    "TechSupport": ("No", "Yes", "No internet service")[i % 3],
                    "OnlineSecurity": ("Yes", "No", "No internet service")[i % 3]}
        if i >= 40:
            error = i % 5
            if error == 0:
                customer["tenure"] = -1
            elif error == 1:
                customer["Contract"] = "<script>alert(1)</script>"
            elif error == 2:
                customer["MonthlyCharges"] = "not-a-number"
            elif error == 3:
                customer["extra"] = "x" * 17000
            else:
                customer["MonthlyCharges"] = float("nan")
        if first_size is None:
            first_size = len(json.dumps(customer).encode())
        request("/predict", customer)
    stats_text = subprocess.check_output(["docker", "stats", "--no-stream", "--format", "{{json .}}", CONTAINER], text=True)
    stats = json.loads(stats_text)
    logs_text = subprocess.check_output(["docker", "logs", CONTAINER], stderr=subprocess.STDOUT, text=True)
    logs = request_logs(logs_text.splitlines())
    summary = summarize(logs)
    if summary["predict_requests"] != 50 or summary["predict_success"] != 40 or summary["predict_4xx"] != 10:
        raise RuntimeError("Unexpected request or log count")
    image = json.loads(subprocess.check_output(["docker", "image", "inspect", "mlops-churn-api:local"], text=True))[0]
    package_bytes = int(subprocess.check_output([
        "docker", "exec", CONTAINER, "python", "-c",
        "from pathlib import Path; print(sum(p.stat().st_size for p in Path('/model').rglob('*') if p.is_file()))",
    ]))
    resources = {"image_size_bytes": image["Size"],
                 "package_size_bytes": package_bytes,
                 "example_json_bytes": first_size, "container_memory": stats["MemUsage"],
                 "container_cpu_percent": stats["CPUPerc"],
                 "measurement": "docker stats --no-stream после последовательных запросов; не пиковая нагрузка"}
    write_json(Path("artifacts/monitoring_logs.json"), logs)
    write_json(Path("artifacts/monitoring_summary.json"), summary)
    write_json(Path("artifacts/resource_measurement.json"), resources)
    print(json.dumps({"summary": summary, "resources": resources}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
