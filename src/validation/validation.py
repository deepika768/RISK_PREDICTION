import os
import pandas as pd
import yaml

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def validate(df):
    config = load_config("configs/ingestion_config.yaml")
    raw_path = config["dataset"]["raw_data_path"]
    file_name = config["dataset"]["file_name"]

    file_path = os.path.join(raw_path, file_name)


    print("Running data quality checks...")

    # -------- BASIC CHECKS -------- #
    assert not df.empty, "Dataset is empty!"

    required_columns = ["class", "age"]
    for col in required_columns:
        assert col in df.columns, f"Missing column: {col}"

    assert df["class"].isnull().sum() == 0, "Target column has nulls!"

    assert df["age"].between(18, 100).all(), "Age has invalid values!"

    assert 500 <= len(df) <= 5000, "Unexpected row count!"

    null_ratio = df.isnull().mean()
    bad_cols = null_ratio[null_ratio > 0.4]

    assert bad_cols.empty, f"Too many nulls in columns: {list(bad_cols.index)}"

    print("✅ Data validation passed.")

if __name__ == "__main__":
    validate(df)
