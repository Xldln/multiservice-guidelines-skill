---
name: multiservice-guidelines
description: Decouple monolithic TCP/ZMQ socket-based inference scripts into a modular FastAPI microservice architecture. Use when converting a raw socket server (ZMQ REP/REQ, TCP) into clean FastAPI endpoints with proper separation of concerns — Pydantic entities, controller routers, service wrappers, and lifecycle management.
user-invocable: true
license: MIT
---

# Multi-Service Guidelines

## Overview

This skill provides a systematic workflow for converting a legacy monolithic inference script (typically using ZMQ/TCP socket-based communication) into a modern, modular FastAPI microservice. The process separates concerns into distinct layers — entities, utilities, inference logic, controllers, and application entry points — enabling maintainability, testability, and clean API contracts.

The reference case in `service_reference/` demonstrates converting a `YOLOZMQServer` (a ZMQ REP socket-based YOLO inference server) into a FastAPI service composed of:

| Layer          | Reference File                     | Responsibility                                      |
|----------------|------------------------------------|-----------------------------------------------------|
| Legacy Script  | `decoupling_script.py`             | Original monolithic ZMQ/TCP socket server           |
| Entities       | `InstanceSegmentEntity.py`         | Pydantic request/response models                    |
| Utilities      | `tools.py`                         | Stateless helper functions (image codec, etc.)      |
| Service        | `InstanceSegmentInfer.py`          | Core inference logic wrapped in a class             |
| Controller     | `InstanceSegController.py`         | FastAPI router with endpoint handlers               |
| Entry Point    | `service_InsenceSeg.py`            | FastAPI app creation with lifespan and health check |
| Configuration  | `config.yaml`                      | Externalized YAML config (model path, thresholds)   |

---

## Step 1 — Analyze the Legacy Script

Read the original decoupling script thoroughly to identify the following categories of code:

1. **Configuration loading** — arguments, environment variables, config files, hardcoded paths/thresholds.
2. **Utility functions** — stateless helpers such as base64 encode/decode, logging, image format conversion, timestamp formatting.
3. **Initialization logic** — model loading, resource allocation, socket binding.
4. **Core processing/inference logic** — the main algorithm that transforms inputs into outputs.
5. **Network/I/O layer** — ZMQ `recv_json`/`send_json`, TCP binding, event loops (`while True`), request parsing from raw dicts.
6. **Response assembly** — manual dict construction for the response payload.
7. **Error handling** — try/except blocks around request processing.

**Key questions to answer:**
- What are the request fields and their types?
- What are the response fields and their types?
- Which parameters are configuration vs. per-request?
- Which functions have side effects vs. are pure?
- What is the error contract (how are errors reported to the client)?

---

## Step 2 — Define Pydantic Entity Classes

Create an entity file (e.g., `*Entity.py`) that defines the API contract as Pydantic models. This replaces the raw `dict`-based request/response in the legacy script.

### 2.1 Nested Response Models

Extract any repeated sub-structures into their own Pydantic models. For example, a `Detection` result:

```python
from pydantic import BaseModel, Field
from typing import Optional

class Detection(BaseModel):
    id: int = Field(..., description="Global detection ID")
    label: str = Field(..., description="Class name")
    class_name: str = Field(..., alias="class")
    class_id: int = Field(..., description="Class ID")
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    bbox: list[float] = Field(default_factory=list, description="Bounding box [x1, y1, x2, y2]")
    mask_png_b64: Optional[str] = Field(None, description="Segmentation mask PNG base64")
```

### 2.2 Request Model

Map every field the legacy script reads from the incoming dict into a Pydantic model with appropriate types and defaults:

```python
class PredictRequest(BaseModel):
    request_id: str = Field(default="", description="Unique request identifier")
    image_b64: str = Field(..., description="BGR image base64-encoded")
    conf: Optional[float] = Field(None, ge=0.0, le=1.0)
    tracker: Optional[str] = Field(None)
    persist: Optional[bool] = Field(None)
    return_masks: Optional[bool] = Field(None)
    return_annotated_image: Optional[bool] = Field(None)
    show_window: Optional[bool] = Field(None)
    # Preserve backward-compatible fields even if unused
    prompts: list[str] = Field(default_factory=list)
    clear_previous: bool = Field(True)
```

### 2.3 Response Model

Model the response structure the legacy script assembles manually:

```python
class PredictResponse(BaseModel):
    status: str = Field(..., description="'ok' or 'error'")
    request_id: str = Field(default="")
    num_detections: int = Field(0)
    detections: list[Detection] = Field(default_factory=list)
    annotated_image_b64: Optional[str] = Field(None)
    elapsed_sec: float = Field(0.0)
    message: Optional[str] = Field(None, description="Error message when status='error'")
```

**Rules:**
- Use `Field(...)` for required fields, `Field(default=...)` for optional ones.
- Use `Optional[X] = Field(None)` for truly optional fields that may be absent.
- Preserve all legacy fields including backward-compatibility stubs.
- Use `alias` when the JSON key is a Python reserved word (e.g., `class`).

---

## Step 3 — Extract Utility Functions

Move all stateless helper functions from the legacy script into a dedicated `tools.py` (or similarly named utility file). These functions should have no side effects and no dependency on class state.

Common utilities to extract:
- **Image codec**: `decode_bgr_from_base64`, `encode_bgr_to_base64_jpg`, `encode_mask_to_base64_png`
- **Logging helpers**: `log_info`, `log_error`, `log_success`
- **Drawing/visualization**: `_draw_detections` (if present)

Each function should take explicit parameters and return a clear result. Remove any implicit dependencies on global variables or class attributes.

```python
def decode_bgr_from_base64(image_b64: str) -> np.ndarray:
    """Decode a base64-encoded string into a BGR numpy array."""
    image_data = base64.b64decode(image_b64)
    image_array = np.frombuffer(image_data, dtype=np.uint8)
    image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Failed to decode input image from base64.")
    return image_bgr
```

---

## Step 4 — Create the Inference Service Wrapper

Create a service class (e.g., `*Infer.py`) that encapsulates:

1. **Configuration loading** (from the external YAML config file).
2. **Model initialization** (loading the model once at startup).
3. **The core `predict` method** that accepts a Pydantic request and returns a Pydantic response.

### 4.1 Constructor

Load config from a YAML file, extract model parameters, and initialize the model:

```python
class YOLOInfer:
    def __init__(self, config_path: str | Path = "config.yaml"):
        cfg = _load_config(config_path)
        yolo_cfg = cfg.get("yolo", {})
        self.model_path = yolo_cfg.get("model_path")
        self.score_threshold = float(yolo_cfg.get("score_threshold", 0.4))
        self.model = YOLO(str(self.model_path))
        self.model_task = getattr(self.model, "task", "detect")
```

### 4.2 Predict Method

The `predict` method receives a `PredictRequest` and returns a `PredictResponse`. This is the core migration — replacing the raw dict processing with typed Pydantic objects:

```python
def predict(self, req: PredictRequest) -> PredictResponse:
    t_start = time.time()
    try:
        bgr = decode_bgr_from_base64(req.image_b64)
        conf = req.conf if req.conf is not None else self.score_threshold
        # ... run inference ...
        return PredictResponse(
            status="ok",
            request_id=req.request_id,
            num_detections=len(detections),
            detections=detections,
            annotated_image_b64=annotated_image_b64,
            elapsed_sec=round(time.time() - t_start, 4),
        )
    except Exception as e:
        return PredictResponse(
            status="error",
            request_id=req.request_id,
            message=str(e),
            elapsed_sec=round(time.time() - t_start, 4),
        )
```

**Key changes from the legacy approach:**
- Accept and return Pydantic models instead of raw `dict`.
- Convert the monolithic `process_request` method into a focused `predict` method.
- Keep error handling inside `predict` — return an error response, don't let exceptions escape to the HTTP layer.
- Extract complex detection parsing into private helper methods (`_parse_detections`, `_parse_classify`).

---

## Step 5 — Build the FastAPI Controller

Create a controller file (e.g., `*Controller.py`) that defines the FastAPI router with endpoints. The router exposes a module-level engine instance that is initialized by the application lifecycle.

```python
from fastapi import APIRouter, HTTPException, UploadFile, File, Form

infer_router = APIRouter(prefix="/infer", tags=["YOLO Inference"])
infer_engine: YOLOInfer | None = None

def init_engine(config_path: str):
    global infer_engine
    infer_engine = YOLOInfer(config_path)
    return infer_engine

@infer_router.post("/predict", response_model=PredictResponse)
async def predict(body: PredictRequest):
    if infer_engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return infer_engine.predict(body)

@infer_router.post("/predict/file", response_model=PredictResponse)
async def predict_file(file: UploadFile = File(...), ...):
    if infer_engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    image_bytes = await file.read()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    req = PredictRequest(image_b64=image_b64, ...)
    return infer_engine.predict(req)
```

**Guidelines:**
- Use `APIRouter` with a clear prefix and tags.
- Provide a `init_engine(config_path)` function called during application startup.
- Guard every endpoint against uninitialized engine (`503 Service Unavailable`).
- Optionally add convenience endpoints (e.g., file upload-based inference) that construct the same `PredictRequest`.
- Use `response_model` on each endpoint to enable automatic OpenAPI schema generation and validation.

---

## Step 6 — Create the FastAPI Application Entry Point

At first, ask user the service port which the new FastAPI service should listen on, and then filling the port into the code template below.


Create the main service file (e.g., `service_*.py`) that wires everything together:

```python
from contextlib import asynccontextmanager
import uvicorn
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = os.environ.get("CONFIG_PATH", "/workspace/config.yaml")
    init_engine(config_path)
    yield

app = FastAPI(title="Service Name", lifespan=lifespan)
app.include_router(infer_router)

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=False)
```

**Checklist:**
- [ ] Use `asynccontextmanager` for the lifespan to load models before accepting requests.
- [ ] Support config path via environment variable with a sensible default.
- [ ] Include a `/health` endpoint for readiness probes.
- [ ] Run with `uvicorn` on a well-known port.
- [ ] Set `reload=False` in production.

---

## Step 7 — Externalize Configuration

Move all hardcoded paths, thresholds, and settings from the legacy script into a YAML config file:

```yaml
yolo:
  model_path: /workspace/models/weights/best.pt
  score_threshold: 0.4
```

The config file should be the single source of truth. The service wrapper loads it in its constructor. The entry point passes the config path (possibly from an environment variable) to the engine initializer.

---

## Step 8 — Verify and Test

After completing the migration, verify the following:

1. **API contract matches** — Every field in the legacy request dict has a corresponding field in the Pydantic `PredictRequest`. Every field in the legacy response dict has a corresponding field in `PredictResponse`.
2. **Error contract preserved** — The legacy script returns `{"status": "error", "message": "..."}` on failure. The new service's `predict` method returns `PredictResponse(status="error", message=str(e))`.
3. **Default values match** — Optional fields in the Pydantic models should use the same defaults as the legacy script's `req.get("field", default)` calls.
4. **Startup behavior** — The model loads at application startup (during lifespan), not on the first request.
5. **OpenAPI docs** — Visit `/docs` to confirm the Swagger UI renders correctly with all request/response schemas.
6. **Backward compatibility** — If the legacy client still sends fields under old names, use Pydantic `alias` or accept both.

---

## Common Pitfalls

| Pitfall                                      | Solution                                                           |
|----------------------------------------------|--------------------------------------------------------------------|
| Leaving ZMQ context/socket code in the class | Remove all networking; the service class should only do inference  |
| Using `print` instead of structured logging  | Replace with `logging` module for production readiness             |
| Hardcoding config paths in the service class | Accept config path as constructor parameter                        |
| Not guarding against uninitialized engine    | Check `infer_engine is None` and raise `HTTPException(503)`        |
| Mixing async and sync without care           | The `predict` method can be synchronous; FastAPI runs it in a thread pool |
| Forgetting the `/health` endpoint            | Always include it for container orchestration readiness probes     |

---

## File Naming Convention

Based on the reference case pattern:

| Component           | Naming Pattern                   | Example                           |
|---------------------|----------------------------------|-----------------------------------|
| Entity definitions  | `{ServiceName}Entity.py`         | `InstanceSegmentEntity.py`        |
| Utility functions   | `tools.py`                       | `tools.py`                        |
| Inference wrapper   | `{ServiceName}Infer.py`          | `InstanceSegmentInfer.py`         |
| FastAPI controller  | `{ServiceName}Controller.py`     | `InstanceSegController.py`        |
| Application entry   | `service_{ServiceName}.py`       | `service_InsenceSeg.py`           |
| Configuration       | `config.yaml` or `{name}-config.yaml` | `yolo-config.yaml`           |

---

## Summary of the Decoupling Transformation

```
┌──────────────────────────────────────┐
│  Legacy Monolithic Script            │
│  (decoupling_script.py)              │
│                                      │
│  ┌────────────────────────────────┐  │
│  │  Config + Args Parsing         │  │
│  ├────────────────────────────────┤  │
│  │  Utility Functions (base64,    │  │
│  │  logging, image codec)        │  │
│  ├────────────────────────────────┤  │
│  │  Model Loading & Init          │  │
│  ├────────────────────────────────┤  │
│  │  Core Inference Logic          │  │
│  ├────────────────────────────────┤  │
│  │  ZMQ Socket Loop               │  │
│  │  (recv_json → process →        │  │
│  │   send_json)                   │  │
│  ├────────────────────────────────┤  │
│  │  Error Handling                │  │
│  └────────────────────────────────┘  │
└──────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────┐
│  Decoupled FastAPI Microservice      │
│                                      │
│  config.yaml ────────────► Service   │
│  (external config)          Wrapper  │
│                                      │
│  *Entity.py ─────────────► Controller│
│  (Pydantic models)                   │
│                                      │
│  tools.py ───────────────► Service   │
│  (pure helpers)            Wrapper   │
│                                      │
│  *Infer.py ──────────────► Controller│
│  (inference logic)                   │
│                                      │
│  *Controller.py ─────────► Entry     │
│  (API endpoints)           Point     │
│                                      │
│  service_*.py ───────────► uvicorn   │
│  (FastAPI app)                       │
└──────────────────────────────────────┘
```
