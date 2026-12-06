import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pipeline.experiment_2 import predict
from pipeline.config import FEATURES, RANDOM_STATE
from pipeline.train import prepare, read_eval, validate_input


def test_prepare_missing_total_and_no_target_leakage():
    row = {"tenure": 0, "MonthlyCharges": 20.0, "TotalCharges": " ", "Contract": "Month-to-month",
           "InternetService": "No", "PaymentMethod": "Mailed check", "TechSupport": "No internet service",
           "OnlineSecurity": "No internet service", "customerID": "excluded", "Churn": "Yes"}
    result = prepare(pd.DataFrame([row]))
    assert result.columns.tolist() == FEATURES
    assert pd.isna(result.loc[0, "TotalCharges"])


def test_eval_validation_and_inference():
    cases = read_eval()
    assert len(cases) == 20 and len({c["id"] for c in cases}) == 20
    assert [validate_input(c["input"]) for c in cases] == [True] * 16 + [False] * 4
    for name in ("baseline", "candidate"):
        pipe = joblib.load(f"artifacts/{name}.joblib")
        prediction = pipe.predict(prepare(pd.DataFrame([cases[0]["input"]])))
        assert prediction[0] in (0, 1)


def test_split_disjoint():
    splits = json.loads(Path("artifacts/split_indices.json").read_text())
    assert splits["seed"] == RANDOM_STATE
    sets = [set(splits[k]) for k in ("train", "validation", "test", "eval")]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    assert sum(map(len, sets)) == 7043


def test_inference_uses_saved_threshold():
    bundle = joblib.load("artifacts/experiment_2/selected_model.joblib")
    row = pd.read_csv("data/raw/telco.csv").iloc[[0]]
    probability = bundle["pipeline"].predict_proba(row)[:, 1]
    assert np.array_equal(predict(bundle, row), (probability >= bundle["threshold"]).astype(int))
    assert np.array_equal(predict({**bundle, "threshold": 0.0}, row), [1])
    assert np.array_equal(predict({**bundle, "threshold": 1.01}, row), [0])
