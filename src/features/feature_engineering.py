import os
import pandas as pd
import yaml
from sklearn.preprocessing import OneHotEncoder

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def feature_engineering(df):
    config = load_config("configs/ingestion_config.yaml")
    raw_path = config["dataset"]["raw_data_path"]
    processed_path = "data/processed"
    file_name = config["dataset"]["file_name"]

    os.makedirs(processed_path, exist_ok=True)

    #df = pd.read_csv(os.path.join(raw_path, file_name))

    print("Starting feature engineering...")

    # Target
    y = df["class"].map({"good": 0, "bad": 1})

    X = df.drop(columns=["class"])

    # Identify categorical
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    print(f"Categorical cols: {cat_cols}")
    print(f"Numerical cols: {num_cols}")

    # Encode categorical
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded = encoder.fit_transform(X[cat_cols])

    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))

    # Combine
    final_df = pd.concat(
        [X[num_cols].reset_index(drop=True), encoded_df.reset_index(drop=True), y],
        axis=1,
    )

  
    final_df.rename(columns={"class": "target"}, inplace=True)

    output_file = os.path.join(processed_path, "credit_features_v1.csv")
    final_df.to_csv(output_file, index=False)

    X_transformed = final_df.drop(columns=["target"])
    y = final_df["target"]

    print("Final shape:", X_transformed.shape)
    print("Features saved to:", output_file)

    return X_transformed, y, encoder


  
    

if __name__ == "__main__":
    feature_engineering()
