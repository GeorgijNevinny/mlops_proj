import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pipeline.config import CATEGORICAL, DATA_SHA256, FEATURES, MIN_F1, NUMERIC, RANDOM_STATE, TARGET

DATA = Path("data/raw/telco.csv")
EVAL = Path("eval/cases-v1.jsonl")


def read_eval():
    return [json.loads(line) for line in EVAL.read_text().splitlines()]


def prepare(frame):
    x = frame[FEATURES].copy()
    for column in NUMERIC:
        x[column] = pd.to_numeric(x[column], errors="coerce")
    return x


def validate_input(record):
    allowed = {
        "Contract": {"Month-to-month", "One year", "Two year"},
        "InternetService": {"DSL", "Fiber optic", "No"},
        "PaymentMethod": {"Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"},
        "TechSupport": {"Yes", "No", "No internet service"},
        "OnlineSecurity": {"Yes", "No", "No internet service"},
    }
    if set(record) != set(FEATURES):
        return False
    for col in NUMERIC:
        value = record[col]
        if col == "TotalCharges" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            return False
    if record["tenure"] > 72 or record["tenure"] % 1 != 0:
        return False
    return all(isinstance(record[k], str) and record[k] in values for k, values in allowed.items())


def metrics(y, pred):
    return {"f1": f1_score(y, pred, zero_division=0), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def model(classifier):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return Pipeline([("preprocess", ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)])),
                     ("model", classifier)])


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Invalid dataset SHA-256")
    raw = pd.read_csv(DATA)
    x = prepare(raw)
    y = raw[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unknown target")
    # Border cases are defined without model predictions: first four zero-tenure records.
    boundary = x.index[x.tenure == 0][:4].tolist()
    remaining = x.drop(index=boundary)
    _, ordinary = train_test_split(remaining.index, test_size=12, stratify=y.loc[remaining.index], random_state=RANDOM_STATE)
    eval_indices = list(ordinary) + boundary
    cases = []
    for n, idx in enumerate(eval_indices):
        record = x.loc[idx].astype(object).where(pd.notna(x.loc[idx]), None).to_dict()
        cases.append({"id": f"eval-{n+1:02d}", "category": "ordinary" if n < 12 else "boundary",
                      "input": record, "expected": int(y.loc[idx])})
    template = cases[0]["input"]
    invalid = [{**template, "tenure": -1}, {**template, "MonthlyCharges": "abc"},
               {**template, "Contract": "invalid"}, {k: v for k, v in template.items() if k != "PaymentMethod"}]
    cases.extend({"id": f"eval-{n+17:02d}", "category": "invalid", "input": record,
                  "expected": "validation_error"} for n, record in enumerate(invalid))
    assert all(validate_input(c["input"]) for c in cases[:16])
    assert all(not validate_input(c["input"]) for c in cases[16:])
    Path("eval").mkdir(exist_ok=True)
    Path("artifacts").mkdir(exist_ok=True)
    EVAL.write_text("".join(json.dumps(case, allow_nan=False) + "\n" for case in cases), encoding="utf-8")
    remaining = x.drop(index=eval_indices)
    train, temp = train_test_split(remaining.index, test_size=0.30, stratify=y.loc[remaining.index], random_state=RANDOM_STATE)
    val, test = train_test_split(temp, test_size=0.5, stratify=y.loc[temp], random_state=RANDOM_STATE)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test) or set(eval_indices) & set(remaining.index))
    models = {"baseline": model(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
              "candidate": model(RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=1, random_state=RANDOM_STATE))}
    results = {}
    predictions = {c["id"]: {"category": c["category"], "expected": c["expected"]} for c in cases}
    for name, pipe in models.items():
        pipe.fit(x.loc[train], y.loc[train])
        validation = metrics(y.loc[val], pipe.predict(x.loc[val]))
        validation["gate_pass"] = validation["f1"] >= MIN_F1
        results[name] = {"validation": validation}
    # Выбор выполняется до расчёта метрик на test и eval.
    chosen = max(results, key=lambda n: results[n]["validation"]["f1"])
    for name, pipe in models.items():
        result = results[name]
        for split, indices in [("test", test), ("eval", eval_indices)]:
            pred = pipe.predict(x.loc[indices])
            result[split] = metrics(y.loc[indices], pred)
            result[split]["gate_pass"] = result[split]["f1"] >= MIN_F1
            if split == "eval":
                for case, prediction in zip(cases[:16], pred):
                    predictions[case["id"]][name] = int(prediction)
        for case in cases[16:]:
            predictions[case["id"]][name] = "validation_error" if not validate_input(case["input"]) else "unexpected_valid"
        joblib.dump(pipe, f"artifacts/{name}.joblib")
        result["parameters"] = pipe.named_steps["model"].get_params()
        results[name] = result
    report = {"seed": RANDOM_STATE, "threshold": MIN_F1, "dataset_sha256": DATA_SHA256, "features_version": "1.0",
              "features": FEATURES, "eval_version": "1.0", "python": platform.python_version(),
              "libraries": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
              "dataset": {"rows": len(raw), "columns": len(raw.columns), "missing_raw": raw.isna().sum().to_dict(),
                          "total_charges_missing_after_conversion": int(x.TotalCharges.isna().sum()),
                          "duplicate_rows": int(raw.duplicated().sum()), "duplicate_customer_ids": int(raw.customerID.duplicated().sum()),
                          "dtypes": raw.dtypes.astype(str).to_dict(), "target_counts": raw[TARGET].value_counts().to_dict()},
              "split_sizes": {"train": len(train), "validation": len(val), "test": len(test), "eval_valid": len(eval_indices)},
              "selected_by_validation_f1": chosen, "models": results}
    write_json(Path("artifacts/metrics.json"), report)
    write_json(Path("artifacts/eval_results.json"), predictions)
    write_json(Path("artifacts/split_indices.json"), {"description": "zero-based CSV data row positions", "seed": RANDOM_STATE,
        "data_sha256": DATA_SHA256, "train": train.tolist(), "validation": val.tolist(), "test": test.tolist(), "eval": eval_indices})
    print(json.dumps({"sizes": report["split_sizes"], "selected": chosen, "metrics": {k: {s: v[s] for s in ("validation", "test", "eval")} for k, v in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
