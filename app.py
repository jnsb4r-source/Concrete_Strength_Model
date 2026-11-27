
# =========================================================================
# app.py · real-time concrete strength prediction API
# Run from the folder that contains deployment/:
#     uvicorn app:app --reload
# =========================================================================

import json
import sys
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, "deployment")

from concrete_serving import ConcreteStrengthPredictor

predictor = ConcreteStrengthPredictor("deployment", log_path="deployment/prediction_log.csv")

app = FastAPI(title="Concrete Strength Prediction API", version=predictor.config["model_version"])

class ConcreteBatch(BaseModel):
    sample_id: Optional[str] = None
    cement: float
    blast_furnace_slag: float
    fly_ash: float
    water: float
    superplasticizer: float
    coarse_aggregate: float
    fine_aggregate: float
    age: float


@app.get("/health")
def health():
    return {"status": "ok", "model_version": predictor.config["model_version"]}

@app.post("/predict")
def predict(batches: List[ConcreteBatch]):
    raw = pd.DataFrame([b.model_dump() for b in batches])

    try:
        result = predictor.value(raw)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    return json.loads(result.to_json(orient="records"))
