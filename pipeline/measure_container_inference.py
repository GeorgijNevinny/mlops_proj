"""Измеряет вызов модели внутри одноразового контейнера без сетевых запросов."""

import json
import subprocess
from pathlib import Path

from pipeline.train import write_json

CODE = """
import json
import time
import numpy as np
from pipeline.config import SAMPLE
from app.model import load_active_model, predict
model, metadata = load_active_model()
for _ in range(5):
    predict(model, metadata, SAMPLE)
samples = []
for _ in range(50):
    start = time.perf_counter()
    predict(model, metadata, SAMPLE)
    samples.append((time.perf_counter() - start) * 1000)
print(json.dumps({'count': len(samples), 'model_version': metadata['model_version'],
                  'mean_ms': float(np.mean(samples)), 'median_ms': float(np.median(samples)),
                  'p95_ms': float(np.percentile(samples, 95)), 'max_ms': float(max(samples))}))
"""


def main():
    package = Path(".deploy/restored2").resolve()
    output = subprocess.check_output(["docker", "run", "--rm", "--network", "none", "-v",
                                      f"{package}:/model:ro", "mlops-churn-api:local", "python", "-c", CODE], text=True)
    result = json.loads(output)
    result["scope"] = "Вызов локального PyFunc с preprocessing в контейнере; один синтетический вход, 5 прогревочных и 50 последовательных вызовов"
    write_json(Path("artifacts/inference_measurement.json"), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
