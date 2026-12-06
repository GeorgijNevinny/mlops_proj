RANDOM_STATE = 1743
MIN_F1 = 0.60  # Минимальное приемлемое качество учебного выпуска, не бизнес-SLA.
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

SAMPLE = {"tenure": 12, "MonthlyCharges": 55.0, "TotalCharges": 600.0,
          "Contract": "Month-to-month", "InternetService": "DSL", "PaymentMethod": "Mailed check",
          "TechSupport": "No", "OnlineSecurity": "No"}
