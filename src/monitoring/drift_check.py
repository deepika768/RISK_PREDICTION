import pandas as pd
from scipy.stats import ks_2samp

def check_drift(train_path, new_path):
    train = pd.read_csv(train_path)
    new = pd.read_csv(new_path)

    drift_report = {}

    for col in train.columns:
        stat, p = ks_2samp(train[col], new[col])
        drift_report[col] = p < 0.05

    return drift_report


if __name__ == "__main__":
    report = check_drift(
        "data/processed/credit_features_v1.csv",
        "monitoring/new_batch.csv"
    )

    print("Drift Report:")
    print(report)
