"""FastAPI inference service for the selected MLP-02 model."""

from __future__ import annotations

import logging
import math
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manabi_precip.inference import FEATURE_ORDER, MLP02Predictor  # noqa: E402

SERVICE_NAME = "manabi-extreme-precipitation-api"
API_VERSION = "1.0.0"
MODEL_NAME = "MLP-02"
MODEL_SCORE_DESCRIPTION = (
    "Sigmoid-transformed class-weighted model score; not a calibrated "
    "probability of extreme precipitation."
)
THRESHOLD_DESCRIPTION = (
    "Frozen VALIDATION-selected threshold applied to model_score. "
    "A prediction of 'yes' means model_score >= threshold."
)
FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
logger = logging.getLogger(__name__)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


class RootResponse(BaseModel):
    service: str
    api_version: str
    model_name: Literal["MLP-02"]


class HealthResponse(BaseModel):
    status: Literal["healthy", "unhealthy"]
    model_initialized: bool
    scaler_available: bool


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_kind: Literal["raw", "scaled"]
    precip_lag_7d: FiniteFloat
    precip_lag_6d: FiniteFloat
    precip_lag_5d: FiniteFloat
    precip_lag_4d: FiniteFloat
    precip_lag_3d: FiniteFloat
    precip_lag_2d: FiniteFloat
    precip_lag_1d: FiniteFloat

    @model_validator(mode="after")
    def validate_raw_precipitation(self) -> "PredictionRequest":
        if self.input_kind == "raw":
            negative = [
                name
                for name in FEATURE_ORDER
                if getattr(self, name) < 0.0
            ]
            if negative:
                raise ValueError(
                    f"raw precipitation features must be non-negative: {negative}"
                )
        return self


class PredictionResponse(BaseModel):
    logit: float
    model_score: float = Field(..., description=MODEL_SCORE_DESCRIPTION)
    threshold: float = Field(..., description=THRESHOLD_DESCRIPTION)
    prediction: Literal["yes", "no"]
    input_kind: Literal["raw", "scaled"]
    model_name: Literal["MLP-02"]


def create_app(predictor_factory: Callable[[], Any] = MLP02Predictor) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        app.state.model_initialized = False
        app.state.scaler_available = False
        try:
            predictor = predictor_factory()
            if getattr(predictor, "scaler", None) is None:
                raise RuntimeError("predictor has no scaler")
        except Exception:
            logger.warning("MLP-02 predictor initialization failed")
        else:
            app.state.predictor = predictor
            app.state.model_initialized = True
            app.state.scaler_available = True

        try:
            yield
        finally:
            app.state.predictor = None
            app.state.model_initialized = False
            app.state.scaler_available = False

    app = FastAPI(
        title="Manabi Extreme Precipitation Inference API",
        version=API_VERSION,
        description=(
            "Local inference service for the selected MLP-02 model. "
            "Scores are class-weighted model scores, not calibrated probabilities. "
            "Binary predictions use a frozen VALIDATION-selected threshold."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _json_safe(exc.errors())},
        )

    @app.get("/", response_model=RootResponse)
    def root() -> RootResponse:
        return RootResponse(
            service=SERVICE_NAME,
            api_version=API_VERSION,
            model_name=MODEL_NAME,
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
    )
    def health(request: Request, response: Response) -> HealthResponse:
        model_initialized = bool(getattr(request.app.state, "model_initialized", False))
        scaler_available = bool(getattr(request.app.state, "scaler_available", False))
        healthy = model_initialized and scaler_available
        if not healthy:
            response.status_code = 503
        return HealthResponse(
            status="healthy" if healthy else "unhealthy",
            model_initialized=model_initialized,
            scaler_available=scaler_available,
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            422: {"description": "Invalid request data"},
            503: {"description": "Model or scaler unavailable"},
            500: {"description": "Unexpected inference error"},
        },
    )
    def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
        predictor = getattr(request.app.state, "predictor", None)
        model_initialized = bool(getattr(request.app.state, "model_initialized", False))
        scaler_available = bool(getattr(request.app.state, "scaler_available", False))
        if predictor is None or not model_initialized or not scaler_available:
            raise HTTPException(status_code=503, detail="Model or scaler is unavailable")

        record = {name: getattr(payload, name) for name in FEATURE_ORDER}
        try:
            result = predictor.predict(record, input_kind=payload.input_kind)
            logit = float(result.logits[0])
            model_score = float(result.model_scores[0])
            threshold = float(predictor.operating_threshold)
        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid input data: {error}",
            ) from error
        except Exception:
            raise HTTPException(status_code=500, detail="Unexpected inference error") from None

        if not all(math.isfinite(value) for value in (logit, model_score, threshold)):
            raise HTTPException(status_code=500, detail="Unexpected inference error")
        if not 0.0 <= threshold <= 1.0:
            raise HTTPException(status_code=500, detail="Unexpected inference error")

        return PredictionResponse(
            logit=logit,
            model_score=model_score,
            threshold=threshold,
            prediction="yes" if model_score >= threshold else "no",
            input_kind=payload.input_kind,
            model_name=MODEL_NAME,
        )

    return app


app = create_app()

__all__ = ["app", "create_app"]
