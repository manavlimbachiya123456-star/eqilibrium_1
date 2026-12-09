"""
app.py
------
Small FastAPI wrapper around the saved model.

Run:   uvicorn app:app --reload
Docs:  http://127.0.0.1:8000/docs   (Swagger UI)

Educational project only - not a clinical diagnosis tool.
"""

import json
from pathlib import Path
from typing import Annotated, Dict, List

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from predict import FEATURE_NAMES, N_FEATURES, InputError, load_model, predict_sample

# load the saved pipeline once, when the server starts
model = load_model()

# Each value must be a real number: no strings, no booleans, no NaN / infinity
Feature = Annotated[float, Field(strict=True, allow_inf_nan=False)]

# use the example file as the pre-filled example in Swagger
example_path = Path(__file__).parent / "example_input.json"
example_features = json.loads(example_path.read_text())["features"]


class PredictRequest(BaseModel):
    features: List[Feature] = Field(
        ...,
        min_length=N_FEATURES,
        max_length=N_FEATURES,
        description="Exactly 30 numbers, in the feature order listed in example_input.json",
    )

    model_config = {"json_schema_extra": {"example": {"features": example_features}}}


class PredictResponse(BaseModel):
    predicted_class: int
    class_label: str
    probabilities: Dict[str, float]


app = FastAPI(
    title="Breast Cancer Classifier",
    description="Educational project. Not a clinically validated diagnosis tool.",
    version="1.0.0",
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # FastAPI's default error body repeats the bad input. That crashes with a 500 when
    # the input is NaN or infinity (they cannot be written as JSON), so we only return
    # the field and the message instead.
    errors = [
        {"field": ".".join(str(part) for part in err["loc"]), "message": err["msg"]}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/")
def home():
    return {
        "message": "Breast cancer classifier API (educational project). Open /docs to try it.",
        "feature_order": FEATURE_NAMES,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        return predict_sample(request.features, model=model)
    except InputError as err:
        raise HTTPException(status_code=422, detail=str(err))
