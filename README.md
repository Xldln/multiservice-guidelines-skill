# Multiservice Guidelines

Decouple monolithic TCP/ZMQ socket-based inference scripts into modular FastAPI microservices.

## What This Skill Does

Guides you through converting a legacy ZMQ/TCP socket server into a clean FastAPI service with proper separation of concerns:

- **Entities** — Pydantic request/response models
- **Utilities** — Stateless helper functions
- **Service** — Core inference logic wrapper
- **Controller** — FastAPI router with endpoints
- **Entry Point** — FastAPI app with lifespan management
- **Configuration** — Externalized YAML config

## Usage

1. Place your legacy ZMQ/TCP script (e.g., `decoupling_script.py`) and the reference files in `service_reference/`.
2. Invoke: **"Decouple this script into a FastAPI service"** — the skill will walk through all 8 steps automatically.
3. Follow the step-by-step workflow: analyze → entities → utilities → service → controller → entry point → config → verify.

## Reference Files

`service_reference/` contains a worked example converting a YOLO ZMQ server into FastAPI:

| File                         | Role                    |
|------------------------------|-------------------------|
| `decoupling_script.py`       | Original ZMQ/TCP script |
| `InstanceSegmentEntity.py`   | Pydantic models         |
| `tools.py`                   | Utility functions       |
| `InstanceSegmentInfer.py`    | Inference service class |
| `InstanceSegController.py`   | FastAPI router          |
| `service_InsenceSeg.py`      | FastAPI entry point     |
| `config.yaml`                | External config         |


## How to use this skill? 

``` bash

git clone https://github.com/Xldln/multiservice-guidelines-skill.git

mv multiservice-guidelines-skill /path/to/agent/skill_dir

## then use your ai agent load it

```
