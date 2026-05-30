from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from model.predictor import PredictionService

router = APIRouter()

predictor = PredictionService()


class PredictionInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    car_name: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Vehicle name or brand + model",
    )

    cylinders: int = Field(
        ...,
        ge=1,
        le=16,
        description="Number of engine cylinders",
    )

    displacement: float = Field(
        ...,
        ge=0,
        le=1000,
        description="Engine displacement",
    )

    horsepower: float = Field(
        ...,
        ge=1,
        le=500,
        description="Horsepower",
    )

    weight: float = Field(
        ...,
        ge=500,
        le=10000,
        description="Vehicle weight",
    )

    acceleration: float = Field(
        ...,
        ge=0,
        le=30,
        description="Acceleration in seconds",
    )

    model_year: int = Field(
        ...,
        ge=48,
        le=82,
        description="Model year (e.g. 70 for 1970)",
    )

    origin: int = Field(
        ...,
        ge=1,
        le=3,
        description="Origin code: 1=USA, 2=Europe, 3=Japan",
    )


@router.post("/predict")
def predict(payload: PredictionInput):
    try:
        result = predictor.predict(payload.model_dump())
        return result

    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc)},
        )

    except Exception as exc:
        print(f"Prediction error: {exc}")

        return JSONResponse(
            status_code=500,
            content={
                "detail": "Prediction failed. Please verify the inputs and try again."
            },
        )