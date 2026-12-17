from __future__ import annotations

import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile

from predict_and_recommend import load_ensemble_models, predict_image
from rule_engine import get_recommendation


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MODEL_NAME = "VGG16 5-Fold Ensemble"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load ensemble checkpoints once when the API starts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        models_list = load_ensemble_models(device)
    except Exception as exc:
        raise RuntimeError(f"Failed to load ensemble models: {exc}") from exc

    for model in models_list:
        model.eval()

    app.state.device = device
    app.state.models_list = models_list
    yield


app = FastAPI(
    title="Pressure Injury Clinical Decision Support API",
    version="1.0.0",
    lifespan=lifespan,
)


def validate_upload(file: UploadFile) -> str:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(extension.lstrip(".") for extension in ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Accepted formats: {allowed}.",
        )
    return suffix


def save_temporary_upload(file: UploadFile, suffix: str) -> Path:
    temporary_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temporary_path = Path(temporary_file.name)

    try:
        with temporary_file:
            shutil.copyfileobj(file.file, temporary_file)
    except Exception as exc:
        temporary_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Failed to save uploaded image.") from exc

    return temporary_path


def build_response(recommendation: dict[str, Any]) -> dict[str, Any]:
    return {
        "prediction": recommendation["predicted_class"],
        "confidence": recommendation["confidence"],
        "confidence_percent": recommendation["confidence_percent"],
        "confidence_level": recommendation["confidence_level"],
        "recommendations": recommendation["recommendations"],
    }


@app.get("/")
def health_check() -> dict[str, str]:
    return {
        "status": "running",
        "model": MODEL_NAME,
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = validate_upload(file)
    temporary_path = save_temporary_upload(file, suffix)

    try:
        models_list: list[nn.Module] = app.state.models_list
        device: torch.device = app.state.device

        with torch.no_grad():
            predicted_class, confidence = predict_image(
                temporary_path,
                models_list,
                device,
            )

        recommendation = get_recommendation(predicted_class, confidence)
        return build_response(recommendation)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    finally:
        temporary_path.unlink(missing_ok=True)
