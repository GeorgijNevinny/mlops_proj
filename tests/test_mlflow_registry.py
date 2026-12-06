import json
from pathlib import Path

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from pipeline.register_mlflow import EXAMPLE, MODEL_NAME, configure
from pipeline.train import prepare


@pytest.mark.parametrize("name,path", [
    ("baseline-logistic-regression", "artifacts/baseline.joblib"),
    ("candidate-logistic-regression-balanced", "artifacts/experiment_2/selected_model.joblib"),
])
def test_registry_inference_matches_local_model(name, path):
    configure()
    refs = json.loads(Path("artifacts/mlflow_registry.json").read_text())
    info = refs["runs"][name]
    version = MlflowClient().get_model_version(MODEL_NAME, str(info["model_version"]))
    assert version.run_id == info["run_id"]
    loaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version.version}")
    examples = pd.concat([EXAMPLE, EXAMPLE.assign(tenure=48, MonthlyCharges=95.0,
                        TotalCharges=4500.0, Contract="One year"),
                        EXAMPLE.assign(tenure=0, TotalCharges=np.nan)], ignore_index=True)
    actual = loaded.predict(examples)
    saved = joblib.load(path)
    pipeline = saved["pipeline"] if isinstance(saved, dict) else saved
    probability = pipeline.predict_proba(prepare(examples))[:, 1]
    np.testing.assert_allclose(actual["churn_probability"], probability)
    np.testing.assert_array_equal(actual["prediction"], probability >= info["classification_threshold"])
