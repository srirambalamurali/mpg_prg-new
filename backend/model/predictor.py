from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import joblib
import numpy as np
import pandas as pd

RAW_NUMERIC_FIELDS = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
]

SOURCE_COLUMNS = {
    "model_year": "model year",
}

FEATURE_LABELS = {
    "cylinders": "Cylinders",
    "displacement": "Displacement",
    "horsepower": "Horsepower",
    "weight": "Weight",
    "acceleration": "Acceleration",
    "model_year": "Model year",
    "car_name": "Car name",
    "origin": "Origin",
}

ORIGIN_LABELS = {1: "USA", 2: "Europe", 3: "Japan"}

BRAND_ALIASES = {
    "chevy": "chevrolet",
    "chevroelt": "chevroelt",
    "maxda": "maxda",
    "toyouta": "toyouta",
    "vokswagen": "vokswagen",
    "vw": "vw",
}

BASE_DIR = Path(__file__).resolve().parent.parent.parent
PIPELINE_CANDIDATES = [
    BASE_DIR / "backend" / "model" / "final_pipeline.pkl",
    BASE_DIR / "final_pipeline.pkl",
]
CSV_CANDIDATES = [
    BASE_DIR / "auto-mpg.csv",
    BASE_DIR / "backend" / "model" / "auto-mpg.csv",
]


@dataclass(frozen=True)
class FeatureStats:
    median: float
    iqr: float
    min_value: float
    max_value: float


class PredictionService:
    def __init__(self) -> None:
        self.model = self._load_pipeline()
        self.model_feature_names = list(self.model.named_steps["scaler"].feature_names_in_)
        self.brand_columns = [name for name in self.model_feature_names if name.startswith("brand_")]
        self.origin_columns = [name for name in self.model_feature_names if name.startswith("origin_")]
        self.numeric_columns = [
            name
            for name in self.model_feature_names
            if name not in self.brand_columns and name not in self.origin_columns
        ]
        self.stats = self._load_feature_stats()

    def _load_pipeline(self) -> Any:
        for candidate in PIPELINE_CANDIDATES:
            if candidate.exists():
                return joblib.load(candidate)
        raise FileNotFoundError(
            "Could not find final_pipeline.pkl in backend/model or the project root."
        )

    def _load_feature_stats(self) -> dict[str, FeatureStats]:
        for candidate in CSV_CANDIDATES:
            if candidate.exists():
                frame = pd.read_csv(candidate)
                stats: dict[str, FeatureStats] = {}
                for column in RAW_NUMERIC_FIELDS:
                    source_column = SOURCE_COLUMNS.get(column, column)
                    series = pd.to_numeric(frame[source_column], errors="coerce").dropna()
                    q1 = float(series.quantile(0.25))
                    q3 = float(series.quantile(0.75))
                    stats[column] = FeatureStats(
                        median=float(series.median()),
                        iqr=max(q3 - q1, 1.0),
                        min_value=float(series.min()),
                        max_value=float(series.max()),
                    )
                return stats
        raise FileNotFoundError("Could not find auto-mpg.csv for confidence scoring.")

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        row = self._normalize_payload(payload)
        frame = self._build_model_frame(row)
        prediction = float(self.model.predict(frame)[0])
        confidence = self._estimate_confidence(row)
        risk = round(100.0 - confidence, 1)
        risk_level = self._risk_level(confidence)

        return {
            "success": True,
            "prediction": {
                "mpg": round(prediction, 1),
                "confidence": confidence,
                "risk": risk,
                "risk_level": risk_level,
            },
            "analysis": {
                "interpretation": self._interpret_prediction(prediction),
                "origin_label": ORIGIN_LABELS.get(int(row["origin"]), "Unknown"),
                "brand_label": row["brand_label"],
                "feature_profile": self._feature_profile(row),
            },
        }

    def _normalize_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        for column in RAW_NUMERIC_FIELDS:
            if column not in payload:
                raise ValueError(f"Missing required field: {FEATURE_LABELS[column]}")
            normalized[column] = float(payload[column])

        if "car_name" not in payload:
            raise ValueError("Missing required field: Car name")
        car_name = str(payload["car_name"]).strip()
        if len(car_name) < 2:
            raise ValueError("Car name must contain at least two characters")
        normalized["car_name"] = car_name

        if "origin" not in payload:
            raise ValueError("Missing required field: Origin")
        normalized["origin"] = int(payload["origin"])

        normalized["brand_label"] = self._detect_brand(car_name)
        return normalized

    def _build_model_frame(self, row: dict[str, Any]) -> pd.DataFrame:
        zero_row = dict.fromkeys(self.model_feature_names, 0.0)
        frame = pd.DataFrame([zero_row])
        for column in self.numeric_columns:
            if column in row:
                frame.at[0, column] = float(row[column])

        brand_column = f"brand_{row['brand_label']}"
        if brand_column in frame.columns:
            frame.at[0, brand_column] = 1.0

        origin = int(row["origin"])
        if origin == 2 and "origin_2" in frame.columns:
            frame.at[0, "origin_2"] = 1.0
        elif origin == 3 and "origin_3" in frame.columns:
            frame.at[0, "origin_3"] = 1.0

        return frame[self.model_feature_names]

    def _detect_brand(self, car_name: str) -> str:
        tokens = re.split(r"\s+", car_name.lower())
        first_token = re.sub(r"[^a-z0-9-]", "", tokens[0])
        brand = BRAND_ALIASES.get(first_token, first_token)
        if f"brand_{brand}" in self.brand_columns:
            return brand

        for alias in (brand, first_token):
            if f"brand_{alias}" in self.brand_columns:
                return alias

        if brand in {"mercedes", "volkswagen", "toyota", "chevrolet", "mazda"}:
            for candidate in self.brand_columns:
                if candidate.endswith(brand):
                    return candidate.replace("brand_", "")

        return "unknown"

    def _estimate_confidence(self, row: dict[str, Any]) -> float:
        distances = []
        for column in RAW_NUMERIC_FIELDS:
            stats = self.stats[column]
            value = float(row[column])
            distance = abs(value - stats.median) / stats.iqr
            distances.append(distance)

        average_distance = mean(distances)
        confidence = 35.0 + 65.0 * math.exp(-average_distance / 1.8)

        if row["brand_label"] == "unknown":
            confidence -= 10.0

        if int(row["origin"]) not in ORIGIN_LABELS:
            confidence -= 8.0

        return round(float(np.clip(confidence, 35.0, 99.0)), 1)

    def _risk_level(self, confidence: float) -> str:
        if confidence >= 85:
            return "Low"
        if confidence >= 65:
            return "Moderate"
        return "High"

    def _interpret_prediction(self, prediction: float) -> str:
        if prediction >= 30:
            return "Excellent fuel efficiency"
        if prediction >= 22:
            return "Balanced efficiency"
        if prediction >= 16:
            return "Below-average efficiency"
        return "Fuel-intensive configuration"

    def _feature_profile(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        profile = []
        for column in RAW_NUMERIC_FIELDS:
            value = float(row[column])
            stats = self.stats[column]
            if value < stats.min_value or value > stats.max_value:
                status = "outside historical range"
            else:
                status = "within historical range"
            profile.append(
                {
                    "label": FEATURE_LABELS[column],
                    "value": value,
                    "status": status,
                }
            )

        profile.append(
            {
                "label": "Car brand",
                "value": row["brand_label"],
                "status": "derived from the car name",
            }
        )
        profile.append(
            {
                "label": "Origin",
                "value": ORIGIN_LABELS.get(int(row["origin"]), "Unknown"),
                "status": "encoded for model input",
            }
        )
        return profile
