"""MLflow inference adapter for a saved pipeline and classification threshold."""

import joblib
import mlflow.pyfunc
import pandas as pd

from pipeline.train import prepare


class ChurnModel(mlflow.pyfunc.PythonModel):
    def __init__(self, threshold):
        self.threshold = threshold

    def load_context(self, context):
        saved = joblib.load(context.artifacts["pipeline"])
        self.pipeline = saved["pipeline"] if isinstance(saved, dict) else saved
        if isinstance(saved, dict) and saved["threshold"] != self.threshold:
            raise ValueError("Saved threshold does not match model configuration")

    def predict(self, context, model_input, params=None):
        probability = self.pipeline.predict_proba(prepare(model_input))[:, 1]
        return pd.DataFrame({"churn_probability": probability,
                             "prediction": (probability >= self.threshold).astype(int)})
