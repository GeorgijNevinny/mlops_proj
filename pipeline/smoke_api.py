"""Проверка реального HTTP-сервиса с синтетическим запросом."""

import json
import sys
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pipeline.config import SAMPLE
from pipeline.train import write_json

BASE_URL = "http://127.0.0.1:8000"
def request(path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    call = Request(BASE_URL + path, data=body, headers={"Content-Type": "application/json"})
    try:
        response = urlopen(call, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        content = response.read()
        return {"status_code": response.status, "request_id": response.headers.get("x-request-id"),
                "body": json.loads(content) if path != "/docs" else "Swagger UI HTML"}


def check_http():
    results = {"health": request("/health"), "version": request("/version"),
               "predict": request("/predict", SAMPLE),
               "invalid": request("/predict", {**SAMPLE, "tenure": -1}),
               "docs": request("/docs")}
    assert [results[k]["status_code"] for k in results] == [200, 200, 200, 422, 200]
    assert results["health"]["body"]["status"] == "ready"
    assert results["predict"]["body"]["model_version"] == results["version"]["body"]["model_version"]
    for value in results.values():
        if isinstance(value["body"], dict):
            assert value["request_id"] == value["body"]["request_id"]
    return results


def request_logs(lines):
    records = []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and "request_id" in entry and "status_code" in entry:
            records.append(entry)
    return records


def main():
    Path(".release").mkdir(exist_ok=True)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=".release") as output:
        process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                                    "--port", "8000", "--no-access-log", "--log-level", "warning"],
                                   stdout=output, stderr=subprocess.STDOUT)
        try:
            for attempt in range(60):
                if process.poll() is not None:
                    raise RuntimeError("Uvicorn exited before becoming ready")
                try:
                    request("/health")
                    break
                except (URLError, ConnectionError, TimeoutError):
                    time.sleep(0.5)
            else:
                raise TimeoutError("Uvicorn did not become reachable")
            results = check_http()
        finally:
            process.terminate()
            process.wait(timeout=15)
        output.seek(0)
        logs = request_logs(output)
    by_id = {entry["request_id"]: entry for entry in logs}
    assert all(value["request_id"] in by_id for value in results.values())
    prediction = results["predict"]
    assert by_id[prediction["request_id"]]["prediction"] == prediction["body"]["churn"]
    write_json(Path("artifacts/api_smoke.json"), results)
    write_json(Path("artifacts/api_smoke_logs.json"), logs)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
