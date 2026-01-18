from src.ingestion.data_ingestion import ingest_data
from src.validation.validation import validate
from src.features.feature_engineering import feature_engineering
from src.components.model_trainer import ModelTrainer


def run_pipeline():
    print("🚀 Starting Training Pipeline...")

    df = ingest_data()
    print("PIPELINE DF TYPE:", type(df))
    validate(df)

    X, y, preprocessor = feature_engineering(df)

    trainer = ModelTrainer()
    trainer.train(X, y, preprocessor)

    print("✅ Pipeline Completed Successfully")


if __name__ == "__main__":
    run_pipeline()
