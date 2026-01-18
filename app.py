from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from src.pipeline.predict_pipeline import PredictPipeline


app = FastAPI()
pipeline = PredictPipeline()

class CreditInput(BaseModel):
    checking_status: str
    duration: int
    credit_history: str
    purpose: str
    credit_amount: int
    savings_status: str
    employment: str
    installment_commitment: int
    personal_status: str
    other_parties: str
    residence_since: int
    property_magnitude: str
    age: int
    other_payment_plans: str
    housing: str
    existing_credits: int
    job: str
    num_dependents: int
    own_telephone: str
    foreign_worker: str


@app.get("/")
def home():
    return {"message": "Credit Risk API Running"}



@app.post("/predict")
def predict(data: CreditInput):
    df = pd.DataFrame([data.dict()])
    pred = pipeline.predict(df)
    return {"prediction": int(pred[0])}
