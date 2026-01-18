import os
import pandas as pd
import yaml
import requests


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ingest_data():
    config = load_config("configs/ingestion_config.yaml")

    raw_path = config["dataset"]["raw_data_path"]
    file_name = config["dataset"]["file_name"]
    url = config["dataset"].get("source_url", None)


    os.makedirs(raw_path, exist_ok=True)
    file_path = os.path.join(raw_path, file_name)

    if not os.path.exists(file_path):
        print("Fetching data...")
        r = requests.get(url)
        r.raise_for_status()
        with open(file_path, "wb") as f:
            f.write(r.content)
    else:
        print("Raw data already exists. Skipping fetch.")

    df = pd.read_csv(file_path)
    print("✅ Data loaded:", df.shape)

    return df   # 👈 MUST be here, inside function
