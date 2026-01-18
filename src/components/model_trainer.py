import os
import joblib
import logging
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


class ModelTrainer:

    def __init__(self, artifacts_dir="artifacts"):
        self.artifacts_dir = artifacts_dir
        os.makedirs(self.artifacts_dir, exist_ok=True)

    def train(self, X, y, preprocessor):

        logging.info("Starting model training...")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        print("\nClassification Report:\n", classification_report(y_test, y_pred))
        print("ROC AUC:", roc_auc_score(y_test, y_prob))

        model_path = os.path.join(self.artifacts_dir, "model.pkl")
        joblib.dump(model, model_path)

        logging.info(f"Model saved at {model_path}")

        preprocessor_path = os.path.join(self.artifacts_dir, "preprocessor.pkl")
        joblib.dump(preprocessor, preprocessor_path)

        print(f"Preprocessor saved at {preprocessor_path}")


        return model
    
        with mlflow.start_run():
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            roc_auc = roc_auc_score(y_test, preds)

            mlflow.log_param("solver", "lbfgs")
            mlflow.log_param("max_iter", 1000)

            mlflow.log_metric("roc_auc", roc_auc)

            mlflow.sklearn.log_model(model, "model")



if __name__ == "__main__":
    print("Run this from pipeline, not directly.")
