import pandas as pd
import joblib
import os

class PredictPipeline:
    def __init__(self):
        self.model = joblib.load("artifacts/model.pkl")
        self.preprocessor = joblib.load("artifacts/preprocessor.pkl")

    def predict(self, df: pd.DataFrame):
        # Transform input
        X = self.preprocessor.transform(df)

        # Predict
        preds = self.model.predict(X)

        # Save predictions for monitoring
        os.makedirs("monitoring", exist_ok=True)

        log_df = df.copy()
        log_df["prediction"] = preds

        log_path = "monitoring/predictions_log.csv"
        write_header = not os.path.exists(log_path)

        log_df.to_csv(log_path, mode="a", header=write_header, index=False)

        return preds


if __name__ == "__main__":
    # Sample test input
    sample = {
        "checking_status": "0<=X<200",
        "duration": 12,
        "credit_history": "existing paid",
        "purpose": "radio/tv",
        "credit_amount": 1000,
        "savings_status": "100<=X<500",
        "employment": "1<=X<4",
        "installment_commitment": 4,
        "personal_status": "male single",
        "other_parties": "none",
        "residence_since": 2,
        "property_magnitude": "real estate",
        "age": 35,
        "other_payment_plans": "none",
        "housing": "own",
        "existing_credits": 1,
        "job": "skilled",
        "num_dependents": 1,
        "own_telephone": "yes",
        "foreign_worker": "yes",
    }

    # Convert to DataFrame
    df = pd.DataFrame([sample])

    # Save incoming batch (optional monitoring)
    os.makedirs("monitoring", exist_ok=True)
    df.to_csv("monitoring/new_batch.csv", index=False)

    pipeline = PredictPipeline()
    print("Prediction:", pipeline.predict(df))
