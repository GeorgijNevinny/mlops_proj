import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from pipeline.config import SAMPLE
from app.model import load_active_model, predict
from app.schemas import CustomerInput, Prediction

logger = logging.getLogger("churn.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.propagate = False
logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
MAX_BYTES = int(os.getenv("MAX_REQUEST_BYTES", "16384"))
if MAX_BYTES <= 0:
    raise ValueError("MAX_REQUEST_BYTES must be positive")

@asynccontextmanager
async def lifespan(application):
    application.state.model = None
    application.state.metadata = None
    try:
        model, metadata = load_active_model()
        predict(model, metadata, SAMPLE)
        application.state.model = model
        application.state.metadata = metadata
    except Exception:
        logger.error(json.dumps({"event": "model_load_failed"}))
    yield


app = FastAPI(title="Customer Churn API", version="1.0.0", lifespan=lifespan)


class RequestMiddleware:
    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.application(scope, receive, send)
            return
        request_id = str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.monotonic()
        status = 500
        response_started = False

        async def send_with_id(message):
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                status = message["status"]
                response_started = True
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode()))
            await send(message)

        try:
            if scope["method"] in {"POST", "PUT", "PATCH"}:
                chunks = []
                size = 0
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    size += len(chunk)
                    if size > MAX_BYTES:
                        response = JSONResponse({"detail": "Request body too large", "request_id": request_id}, status_code=413)
                        await response(scope, receive, send_with_id)
                        return
                    chunks.append(chunk)
                    if not message.get("more_body", False):
                        break
                body = b"".join(chunks)
                consumed = False

                async def replay():
                    nonlocal consumed
                    if not consumed:
                        consumed = True
                        return {"type": "http.request", "body": body, "more_body": False}
                    return await receive()

                await self.application(scope, replay, send_with_id)
            else:
                await self.application(scope, receive, send_with_id)
        except Exception:
            if not response_started:
                response = JSONResponse({"detail": "Internal server error", "request_id": request_id}, status_code=500)
                await response(scope, receive, send_with_id)
        finally:
            endpoint = scope.get("path") if scope.get("path") in {"/", "/predict", "/health", "/version", "/docs", "/openapi.json"} else "/other"
            metadata = getattr(app.state, "metadata", None)
            method = scope["method"] if scope["method"] in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"} else "OTHER"
            logger.log(max(logger.level, logging.DEBUG), json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(), "request_id": request_id,
                "method": method, "endpoint": endpoint, "status_code": status,
                "latency_ms": round((time.monotonic() - started) * 1000, 2),
                **({"prediction": scope["state"]["prediction"]} if "prediction" in scope["state"] else {}),
                "model_version": metadata["model_version"] if metadata else None,
            }))


app.add_middleware(RequestMiddleware)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).with_name("index.html"), media_type="text/html")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse({"detail": "Invalid request", "request_id": request.state.request_id}, status_code=422)


@app.get("/health")
def health(request: Request):
    if app.state.model is None:
        return JSONResponse({"status": "not_ready", "request_id": request.state.request_id}, status_code=503)
    return {"status": "ready", "request_id": request.state.request_id}


@app.get("/version")
def version(request: Request):
    if app.state.model is None:
        return JSONResponse({"detail": "Model unavailable", "request_id": request.state.request_id}, status_code=503)
    return {**app.state.metadata, "request_id": request.state.request_id}


@app.post("/predict", response_model=Prediction)
def predict_churn(customer: CustomerInput, request: Request):
    if app.state.model is None:
        return JSONResponse({"detail": "Model unavailable", "request_id": request.state.request_id}, status_code=503)
    try:
        churn, probability = predict(app.state.model, app.state.metadata, customer.model_dump())
    except Exception:
        app.state.model = None
        return JSONResponse({"detail": "Model unavailable", "request_id": request.state.request_id}, status_code=503)
    request.state.prediction = churn
    return {"churn": churn, "churn_probability": probability,
            "classification_threshold": app.state.metadata["classification_threshold"],
            "model_version": app.state.metadata["model_version"], "request_id": request.state.request_id}
