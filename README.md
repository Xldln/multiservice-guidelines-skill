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

git clone https://github.com/Xldln/multiservice-guidelines.git

mv multiservice-guidelines /path/to/agent/skill_dir

## then use your ai agent load it

```
### Prompt example 
``` bash
Use this skill to help me decouple the ZeroMQServer_lastvit.py script located in the directory. The service for this script runs on port 8082. Follow the rules of the skill to step-by-step decouple lastvit.py and place the components into their corresponding folders under the mindbridge directory. Use 'Lastvit' as the naming keyword.

CN: Use this skill，帮我解耦当前目录下的 ZeroMQServer_lastvit.py 脚本。该脚本的服务运行在 8082 端口。请按照技能规则，一步步解耦 lastvit.py 并放入 mindbridge 目录下对应的文件夹中，命名统一以 Lastvit 为词根。

```
