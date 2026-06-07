# MLFF-Vision Architecture

This document describes the system architecture of MLFF-Vision: component boundaries, data flows, integration points, state management, and design rationale. It is intended for engineers deploying, extending, or auditing the system.

For mathematical foundations, see [mathematics.md](mathematics.md). For setup and API usage, see [README.md](README.md).

---

## Table of Contents

1. [Design Philosophy](#1-design-philosophy)
2. [System Context](#2-system-context)
3. [High-Level Architecture](#3-high-level-architecture)
4. [Component Reference](#4-component-reference)
5. [Data Model](#5-data-model)
6. [Transaction Lifecycle](#6-transaction-lifecycle)
7. [Stage 1: Macro Perception](#7-stage-1-macro-perception)
8. [Stage 2: Spatial MCoT](#8-stage-2-spatial-mcot)
9. [Exception Subsystem](#9-exception-subsystem)
10. [BEV Spatial Index](#10-bev-spatial-index)
11. [VLM Integration Layer](#11-vlm-integration-layer)
12. [Sensor Integration Layer](#12-sensor-integration-layer)
13. [API and Service Layer](#13-api-and-service-layer)
14. [Dashboard and Observability](#14-dashboard-and-observability)
15. [Configuration Architecture](#15-configuration-architecture)
16. [Deployment Topology](#16-deployment-topology)
17. [Failure Modes and Degradation](#17-failure-modes-and-degradation)
18. [Extension Points](#18-extension-points)
19. [Security Considerations](#19-security-considerations)

---

## 1. Design Philosophy

MLFF-Vision adapts EagleVision-style spatial reasoning to **fixed gantry infrastructure**. The core design principles are:

### 1.1 Spatial grounding is enforced in code, not prompts

The VLM is instructed to cite source cameras and request additional views via BEV pose queries. However, the **BEVRetriever** independently validates every query against real camera poses using a similarity function and threshold `τ_s`. Out-of-coverage requests return an explicit error — never a hallucinated frame. This is the operational meaning of spatial grounding.

### 1.2 Static geometry replaces dynamic SLAM

EagleVision reconstructs scene geometry via SLAM per episode. MLFF gantries have **fixed, pre-surveyed** camera and sensor positions. The `BEVMapBuilder` converts civil survey data (YAML config) into:

- A rendered BEV diagram for VLM context
- A viewpoint diversity kernel `K_view`
- A binary coverage mask

This runs **once at installation**, not per transaction.

### 1.3 Dual-stage latency budget

| Stage | Target | Role |
|---|---|---|
| Stage 1 (SPF-DPP) | ~45 ms | Fast, deterministic frame selection |
| Stage 2 (Spatial MCoT) | ~400 ms | Slow, iterative VLM reasoning |
| Exception resolution | Variable | Only on flagged transactions |
| **Total SLA** | **< 800 ms** | Hard requirement for free-flow |

Stage 1 reduces the VLM context to `k` high-value keyframes, bounding Stage 2 input size and latency.

### 1.4 Evidence manifest as audit trail

Every billing field (plate, class, axles) must map to a **source camera ID** in the `EvidenceManifest`. Claims without supporting frames trigger `REVIEW_REQUIRED` regardless of confidence score.

### 1.5 Conservative billing on ambiguity

When RFID declared class and visual axle count disagree, the system applies `final_class = max(rfid_class, visual_class)` — billing at the higher (more expensive) class unless jurisdiction rules specify otherwise.

---

## 2. System Context

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           MLFF Gantry (Physical Layer)                       │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐  ┌──────┐  ┌───────┐  ┌────────────┐  │
│  │ ANPR    │ │ Side    │ │ Overhead│  │LIDAR │  │ RFID  │  │ Inductive  │  │
│  │ Cameras │ │ Cameras │ │ Camera  │  │      │  │ DSRC  │  │ Loops      │  │
│  └────┬────┘ └────┬────┘ └────┬────┘  └──┬───┘  └───┬───┘  └─────┬──────┘  │
│       │           │           │          │          │            │         │
│       └───────────┴───────────┴──────────┴──────────┴────────────┘         │
│                                    │                                          │
│                          Trigger + Frame Buffer                               │
└────────────────────────────────────┼──────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MLFF-Vision (Software Layer)                         │
│                                                                              │
│  ┌──────────────┐    ┌─────────────────────────────────────────────────┐    │
│  │ FastAPI      │    │              Processing Pipeline                 │    │
│  │ api/main.py  │───►│  ExceptionDetector → Stage1 → Stage2 → ExcEng  │    │
│  └──────┬───────┘    └─────────────────────────────────────────────────┘    │
│         │                                                                    │
│         ├── REST: /v1/transaction/process                                    │
│         ├── WS:   /v1/events                                                 │
│         └── GET:  /health, /v1/metrics, /v1/gantry/{id}/status             │
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────────┐  │
│  │ BEVMap       │    │ VLMWrapper   │    │ React Dashboard              │  │
│  │ (pickled)    │    │ Qwen2.5-VL   │    │ (operator monitoring)        │  │
│  └──────────────┘    └──────────────┘    └──────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Downstream Systems                                   │
│  Toll Back-Office │ VToll Account Lookup │ Safety Alerts │ Audit Logs       │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. High-Level Architecture

### 3.1 Layered view

```
┌─────────────────────────────────────────────────────────┐
│  Presentation Layer                                      │
│  FastAPI routes │ WebSocket │ React Dashboard            │
├─────────────────────────────────────────────────────────┤
│  Orchestration Layer                                     │
│  api/main.py │ ExceptionDetector │ ExceptionEngine       │
├─────────────────────────────────────────────────────────┤
│  Pipeline Layer                                          │
│  MacroPerception (Stage 1) │ SpatialMCoTEngine (Stage 2) │
├─────────────────────────────────────────────────────────┤
│  Core Algorithms Layer                                   │
│  SPFDPPSelector │ BEVMapBuilder │ BEVRetriever           │
├─────────────────────────────────────────────────────────┤
│  Model Layer                                             │
│  VLMWrapper (Qwen2.5-VL) │ MockVLM                       │
├─────────────────────────────────────────────────────────┤
│  Integration Layer                                       │
│  Sensor adapters (RFID, LIDAR, Loop, ANPR)               │
├─────────────────────────────────────────────────────────┤
│  Infrastructure Layer                                    │
│  YAML config │ Pickled BEV maps │ PostgreSQL │ Redis     │
└─────────────────────────────────────────────────────────┘
```

### 3.2 Dependency graph

```
api/main.py
  ├── MacroPerception
  │     ├── SPFDPPSelector
  │     │     └── BEVMap.k_view
  │     └── infer_query_type(SensorBundle)
  ├── SpatialMCoTEngine
  │     ├── VLMWrapper
  │     ├── BEVRetriever
  │     │     └── BEVMap (poses, coverage_mask)
  │     └── build_bev_context_text(BEVMap)
  ├── ExceptionDetector
  └── ExceptionEngine
        ├── VLMWrapper (sub-tasks)
        └── BEVRetriever
```

There are **no circular dependencies**. Core modules (`core/`) do not import from pipeline or API layers.

---

## 4. Component Reference

### 4.1 `core/bev/map_builder.py`

| Class | Responsibility |
|---|---|
| `SensorPose` | Single sensor position, orientation, role, semantic weights, coverage radius |
| `BEVMap` | Static spatial index: poses, `K_view`, coverage mask, BEV image, coordinate transforms |
| `BEVMapBuilder` | Offline builder: YAML → BEVMap; save/load pickle |

**Lifecycle**: Built once via `scripts/build_bev_map.py`, loaded at API startup from `pose_db_path`.

### 4.2 `core/dpp/spf_dpp.py`

| Class | Responsibility |
|---|---|
| `CandidateFrame` | One frame from event buffer with semantic weights and sensor index |
| `DPPResult` | Selected frames, scores, L-ensemble matrix, log-det diagnostic |
| `SPFDPPSelector` | SPF-DPP greedy MAP inference |

**Inputs**: List of candidates, `query_type`, pre-computed `K_view`.  
**Outputs**: `k` selected keyframes sorted by timestamp.

### 4.3 `pipeline/stage1/macro_perception.py`

| Function/Class | Responsibility |
|---|---|
| `infer_query_type()` | Map sensor readings → DPP query type |
| `MacroPerception` | Build candidates, run SPF-DPP, return `MacroPerceptionResult` |

### 4.4 `pipeline/stage2/spatial_mcot.py`

| Class | Responsibility |
|---|---|
| `EvidenceManifest` | Structured evidence with per-field camera attribution |
| `TransactionDecision` | Final pipeline output with disposition and timing |
| `SpatialMCoTEngine` | VLM reasoning loop with BEV tool calls |

### 4.5 `pipeline/stage2/bev_retriever.py`

| Class | Responsibility |
|---|---|
| `BEVQuery` | VLM pose query (camera, x, y, r, reason) |
| `RetrievalResult` | Success/failure, similarity scores, retrieved frame |
| `BEVRetriever` | Nearest-camera retrieval with `τ_s` enforcement |
| `compute_spatial_grounding_reward()` | Aggregate `R_spatial` over retrieval log |

### 4.6 `exceptions/exception_engine.py`

| Class | Responsibility |
|---|---|
| `ExceptionType` | Enum of eight exception categories |
| `ExceptionDetector` | Pre-Stage-2 detection from raw sensors |
| `ExceptionEngine` | Routes to specialised async handlers |
| `ExceptionResolution` | Handler output with resolved flag and updated fields |

### 4.7 `models/vlm_wrapper.py`

| Class | Responsibility |
|---|---|
| `VLMWrapper` | Async HF wrapper with thread pool, timeout, mock mode |
| `MockVLM` | Deterministic responses for testing |

### 4.8 `core/sensors/adapters.py`

| Class | Responsibility |
|---|---|
| `SensorBundle` | Normalised container for one vehicle event |
| `RFIDAdapter` / `LIDARAdapter` / `LoopAdapter` / `ANPRAdapter` | Hardware integration stubs |
| `MockSensorSuite` | Scenario-based test data generator |

### 4.9 `api/main.py`

| Component | Responsibility |
|---|---|
| `AppState` | Singleton: VLM, BEV maps, configs, transaction store, WS clients, metrics |
| Routes | REST + WebSocket endpoints |
| `_decode_frame_buffer()` | Base64 → numpy RGB arrays |
| `_build_sensor_bundle()` | Request payload → `SensorBundle` |
| `_broadcast()` | Push transaction to WebSocket clients |

---

## 5. Data Model

### 5.1 Request path

```
TransactionRequest
  ├── gantry_id, lane, timestamp_ms
  ├── frames[]: { camera_id, timestamp_ms, image_b64 }
  ├── rfid_data?: { transponder_id, declared_class, ... }
  ├── sensor_readings?: { lidar_axle_count, lidar_height_m, ... }
  └── loop_signature?: { occupancy_ms, estimated_length_m, loop_class, ... }
         │
         ▼
  frame_buffer: Dict[camera_id → List[np.ndarray H×W×3]]
  SensorBundle(rfid, lidar, loop)
```

### 5.2 Internal pipeline objects

```
MacroPerceptionResult
  ├── keyframes: List[CandidateFrame]
  ├── dpp_result: DPPResult
  ├── query_type: str
  ├── candidate_count: int
  └── latency_ms: float

TransactionDecision
  ├── plate_number, vehicle_class, axle_count, toll_amount_inr
  ├── overall_confidence, processing_status
  ├── evidence: EvidenceManifest
  ├── spatial_grounding_reward, bev_queries_made
  ├── retrieval_results: List[RetrievalResult]
  └── stage1/2/total latency_ms
```

### 5.3 Response path

```
TransactionResponse (Pydantic, JSON-serialisable)
  └── Stored in AppState.transaction_store[transaction_id]
  └── Broadcast via WebSocket to dashboard clients
```

---

## 6. Transaction Lifecycle

```
1. INGEST
   POST /v1/transaction/process
   └── Validate gantry_id exists in state.bev_maps

2. DECODE
   Base64 frames → numpy arrays
   Request fields → SensorBundle

3. STAGE 1 — Macro Perception
   MacroPerception.process(frame_buffer, sensors)
   └── infer_query_type(sensors)
   └── SPFDPPSelector.select(candidates, query_type)
   └── Returns k keyframes

4. EXCEPTION DETECTION (parallel concern)
   ExceptionDetector.detect(sensors)
   └── List[ExceptionType] — used later if disposition is flagged

5. STAGE 2 — Spatial MCoT
   SpatialMCoTEngine.process(...)
   └── VLM loop with BEV queries
   └── EvidenceManifest + TransactionDecision

6. EXCEPTION RESOLUTION (conditional)
   IF exceptions AND status IN (REVIEW_REQUIRED, SOFT_FLAG):
     ExceptionEngine.resolve(first_exception, ...)
     └── May upgrade to AUTO_PROCESSED if confidence ≥ threshold

7. PERSIST + EMIT
   Store in transaction_store
   Update rolling metrics
   Background broadcast to WebSocket clients

8. RESPOND
   Return TransactionResponse to caller
```

**Timing budget allocation**:

```
total_latency_ms = stage1_latency_ms + stage2_latency_ms
                 ≈ 45ms + 400ms + exception_overhead
                 < 800ms SLA
```

---

## 7. Stage 1: Macro Perception

### 7.1 Query type inference

Executed **before** DPP selection so semantic weights align with anticipated exception:

| Condition | `query_type` | Semantic emphasis |
|---|---|---|
| RFID + LIDAR axle mismatch | `class_verify` | `0.6·axle_weight + 0.4·class_weight` |
| Loop length > 8 m | `standard` | Equal average of plate/axle/class weights |
| Default | `plate_read` | `plate_weight` |

Implementation: `infer_query_type()` in `macro_perception.py`.

### 7.2 Candidate frame construction

For each `(camera_id, frame)` in the event buffer:

1. Lookup `SensorPose` in BEV map (skip unknown cameras)
2. Assign `sensor_idx` for `K_view` submatrix indexing
3. Copy semantic weights from pose config
4. Create `CandidateFrame(frame_id, camera_id, timestamp_ms, image, weights, sensor_idx)`

### 7.3 SPF-DPP execution

See [mathematics.md](mathematics.md) Section 3 for full specification.

**Edge case**: If `len(candidates) ≤ k`, return all candidates without DPP optimisation.

### 7.4 Outputs consumed by Stage 2

- Sorted keyframe list (temporal order)
- `query_type` for diagnostics
- `dpp_log_det` for diversity quality monitoring

---

## 8. Stage 2: Spatial MCoT

### 8.1 Initial context assembly

The VLM receives a multi-modal first message:

| Modality | Content |
|---|---|
| Text | BEV coordinate system description + camera table |
| Text | Sensor readings formatted (RFID, LIDAR, loop) |
| Text | SPF-DPP keyframe summary with semantic scores |
| Images | `[bev_map.bev_image] + [keyframe.image for keyframe in keyframes]` |

### 8.2 Reasoning loop state machine

```
                    ┌──────────────┐
                    │   START      │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
              ┌────►│ VLM.generate │◄────┐
              │     └──────┬───────┘     │
              │            │             │
              │     ┌──────▼───────┐     │
              │     │ Parse output │     │
              │     └──┬─────┬──┬──┘     │
              │        │     │  │        │
         bev_query  final  text  max     │
              │     JSON  only rounds    │
              ▼        │     │          │
       ┌──────────┐    │     └──────────┘
       │ BEV      │    │
       │ Retrieve │    │
       └────┬─────┘    │
            │          │
     success│ failure  │
            ▼          ▼
       append frame  append error
            │          │
            └────┬─────┘
                 │
                 ▼
            final JSON? ──yes──► BUILD DECISION
                 │
                 no (and rounds left)
                 └──► continue loop
```

**Loop bounds**: `max_tool_calls + 2` iterations (config default: 6 + 2 = 8).

### 8.3 BEV query protocol

The VLM emits JSON embedded in text:

```json
{"bev_query": {"camera": "CAM_L1_PLATE_ZOOM_F", "x": 1.8, "y": -7.5, "r": 180.0, "reason": "plate confirmation"}}
```

Parsed by regex in `_extract_bev_query()`. Passed to `BEVRetriever.retrieve()`.

### 8.4 Final answer protocol

Required JSON schema (enforced by system prompt):

```json
{
  "plate_number": "MH12AB3456",
  "plate_confidence": 0.92,
  "plate_source_cam": "CAM_L1_FRONT",
  "vehicle_class": 2,
  "class_confidence": 0.94,
  "class_source_cam": "CAM_L1_SIDE_L",
  "axle_count": 2,
  "axle_source_cam": "CAM_L1_SIDE_L",
  "overall_confidence": 0.92,
  "discrepancies": [],
  "reasoning_summary": "..."
}
```

### 8.5 Disposition logic

```python
if evidence.unsupported_claims():     → REVIEW_REQUIRED
elif evidence.discrepancies:
    if conf < soft_thresh:            → REVIEW_REQUIRED
    else:                             → SOFT_FLAG
elif conf >= auto_thresh:            → AUTO_PROCESSED
elif conf >= soft_thresh:            → SOFT_FLAG
else:                                 → REVIEW_REQUIRED
```

Thresholds from `spatial_mcot.auto_process_threshold` and `soft_flag_threshold`.

### 8.6 Toll computation

```python
axle_to_class = {1:1, 2:2, 3:5, 4:6, 5:6, 6:7}
visual_class = axle_to_class.get(visual_axles, declared_class)
final_class = max(declared_class, visual_class)
toll = class_table[final_class].toll_inr
```

Conservative `max()` ensures under-billing is avoided on class ambiguity.

---

## 9. Exception Subsystem

### 9.1 Two-phase exception handling

| Phase | When | Module | Purpose |
|---|---|---|---|
| **Detection** | Before Stage 2 | `ExceptionDetector` | Influence Stage 1 query type; record exception list |
| **Resolution** | After Stage 2, if flagged | `ExceptionEngine` | Targeted BEV query sequences + VLM sub-tasks |

### 9.2 Detection rules

```
NO_TRANSPONDER:     rfid missing or no transponder_id
CLASS_MISMATCH:     |lidar_axles - expected_axles(rfid_class)| >= 1
LIFT_AXLE:          axles < expected AND height > 2.5m
CONVOY:             loop.estimated_length_m > 8.0
STOPPED_VEHICLE:    loop.occupancy_ms > 5000
SENSOR_DISAGREEMENT: rfid_class, lidar_class, loop_class all distinct
```

### 9.3 Handler routing

```
ExceptionEngine.resolve(exc_type, ...)
  └── handlers[exc_type](decision, retriever, frame_buffer, sensors)
        ├── _handle_plate_partial      → 4-step zoom/temporal query sequence
        ├── _handle_class_mismatch     → side camera axle VLM sub-tasks
        ├── _handle_no_transponder     → delegates to plate partial if needed
        ├── _handle_convoy             → wide-angle separation + multi-plate
        ├── _handle_sensor_disagreement→ class mismatch + trailer check
        ├── _handle_lift_axle          → class mismatch + jurisdiction note
        ├── _handle_articulated        → delegates to sensor disagreement
        └── _handle_stopped_vehicle    → safety freeze (never resolved auto)
```

### 9.4 VLM sub-tasks

Exception handlers use focused single-purpose VLM calls:

| Method | Prompt focus | Output |
|---|---|---|
| `_ask_plate()` | Plate OCR | `{plate, confidence}` |
| `_ask_axles()` | Axle count + lift detection | `{axle_count, lift_axle, confidence}` |
| `_ask_vehicle_count()` | Convoy detection | `{count}` |
| `_ask_multiple_plates()` | Multi-vehicle plates | `{vehicles: [{plate, confidence}]}` |
| `_ask_trailer()` | Trailer attachment | `{trailer_detected}` |

Each sub-task is a separate `vlm.generate_async()` call with one image — lower latency than full MCoT loop.

---

## 10. BEV Spatial Index

### 10.1 Coordinate transforms

```
world_to_pixel(x_m, y_m):
  px = (x_m / total_width_m) * width_px
  py = ((y_m + total_length_m/2) / total_length_m) * height_px

pixel_to_world(px, py):
  x_m = (px / width_px) * total_width_m
  y_m = (py / height_px) * total_length_m - total_length_m/2
```

Origin at gantry centre; y-axis spans approach (−) to departure (+).

### 10.2 Coverage mask

Binary `H×W` mask: pixel is `True` if within any sensor's `coverage_radius_m` (rendered as filled circle in pixel space).

Used by `BEVRetriever.is_in_coverage()` for auxiliary checks.

### 10.3 K_view kernel

Built offline from sensor pose graph. See [mathematics.md](mathematics.md) Section 2.

**Validation at build time**: All eigenvalues of `K_view` must be ≥ −1e−6 (PSD check). Failure raises `ValueError`.

**Runtime check**: `GET /v1/gantry/{id}/status` returns `k_view_psd: bool`.

### 10.4 BEV diagram rendering

OpenCV-rendered top-down diagram:

- Lane divider lines
- Gantry centre line (y = 0)
- Sensor positions as coloured circles with orientation arrows
- Role-based colour coding (front_plate=green, side_axle=amber, etc.)

Served to VLM as spatial context image in Stage 2 initial message.

---

## 11. VLM Integration Layer

### 11.1 Model

Default: **Qwen/Qwen2.5-VL-7B-Instruct** via HuggingFace `transformers`.

Config in gantry YAML `vlm` section and hardcoded defaults in `api/main.py` startup.

### 11.2 Async execution model

```
generate_async(conversation)
  └── asyncio.run_in_executor(ThreadPoolExecutor, _generate_sync, ...)
  └── asyncio.wait_for(..., timeout=timeout_ms/1000)
```

HF models are synchronous; thread pool prevents blocking the event loop.

### 11.3 Timeout fallback

If generation exceeds `timeout_ms` (default 600 ms), returns low-confidence JSON with `discrepancies: ["generation_timeout"]` — transaction escalates rather than hanging.

### 11.4 Mock mode

`MLFF_MOCK_VLM=1` or `MockVLM()`:

- No model load
- Deterministic JSON based on prompt keywords
- Simulates BEV query intermediate step before final answer
- Used by all integration tests

### 11.5 Conversation format

Each turn: `{role, content, images?}`

Images passed as numpy arrays or PIL Images; converted to HF multimodal message format internally.

---

## 12. Sensor Integration Layer

### 12.1 SensorBundle normalisation

All hardware-specific readings collapse into:

```
SensorBundle
  ├── rfid: RFIDRead | None
  ├── lidar: LIDARRead | None
  ├── loop: LoopRead | None
  └── raw_anpr: str | None
```

Helper: `has_class_mismatch()` compares RFID declared class to LIDAR axle-derived expectation.

### 12.2 Adapter stubs

Production adapters (`RFIDAdapter`, `LIDARAdapter`, `LoopAdapter`, `ANPRAdapter`) define async interfaces but return `None` — **hardware integration is left to deployment teams**.

Expected protocols:

| Sensor | Interface |
|---|---|
| RFID | Serial / TCP (DSRC 5.9 GHz, UHF EPC Gen2) |
| LIDAR | gRPC stream (Velodyne VLP-16 class) |
| Loop | SNMP poll (inductive loop controller) |
| ANPR | Local model inference on camera frame |

### 12.3 MockSensorSuite scenarios

| Scenario | Use case |
|---|---|
| `clean_car` | Happy path — class 2 car, RFID + LIDAR agree |
| `class_mismatch_truck` | RFID class 2, LIDAR 3 axles |
| `no_transponder` | Missing RFID |
| `convoy` | Loop length 11.2 m |
| `lift_axle_truck` | RFID class 5, LIDAR 2 axles, height 3.4 m |

---

## 13. API and Service Layer

### 13.1 Application state

```python
class AppState:
    vlm: VLMWrapper
    bev_maps: Dict[gantry_id → BEVMap]
    configs: Dict[gantry_id → yaml dict]
    transaction_store: Dict[transaction_id → response dict]
    ws_clients: List[WebSocket]
    metrics: dict  # rolling counters and averages
```

**Note**: `transaction_store` is in-memory. Production deployments should persist to PostgreSQL (URL in config).

### 13.2 Startup sequence

```
1. Load VLMWrapper (mock or real)
2. await vlm.load()
3. Glob config/gantry_*.yaml
4. For each config:
   a. Load YAML into state.configs
   b. Load BEVMap from pose_db_path OR build + save
   c. Store in state.bev_maps
5. Ready to serve
```

### 13.3 Metrics aggregation

Rolling averages updated on each transaction:

- `transactions_total`, `auto_processed`, `soft_flagged`, `review_required`
- `exceptions_resolved` (exception present AND final status AUTO_PROCESSED)
- `avg_latency_ms`, `stage1_avg_ms`, `stage2_avg_ms`

### 13.4 CORS

Currently `allow_origins=["*"]` — restrict in production.

---

## 14. Dashboard and Observability

### 14.1 Dashboard architecture

```
Dashboard.jsx (React)
  └── useLiveTransactions() hook
        └── Currently: mock interval generator
        └── Production: connect to WS /v1/events
```

**UI sections**:

- Header with SLA and auto-rate
- KPI metric cards
- BEV map SVG visualiser
- Exception breakdown grid
- Filterable transaction table with expandable DPP/MCoT details

### 14.2 Observability stack (configured, not fully wired)

| Tool | Config key | Purpose |
|---|---|---|
| Prometheus | `monitoring.prometheus_port` | Metrics export |
| Structlog | `monitoring.log_level` | Structured logging |
| Sentry | `monitoring.sentry_dsn` | Error tracking |

`GET /v1/metrics` exposes application counters. Prometheus client is in dependencies but custom exporters can be added.

### 14.3 Key operational metrics

| Metric | Source | Alert threshold |
|---|---|---|
| `avg_latency_ms` | AppState.metrics | > 800 ms |
| `k_view_psd` | Gantry status | false |
| `spatial_grounding_reward < 0` | Per transaction | > 2% rate |
| `review_required / total` | Metrics | > 5% |

---

## 15. Configuration Architecture

### 15.1 Config hierarchy

```
gantry_<ID>.yaml
  ├── gantry.*           → identity, SLA
  ├── cameras[]          → poses, weights, RTSP
  ├── lidar[] / rfid[] / inductive_loops[]
  ├── bev_map.*          → dimensions, paths
  ├── spf_dpp.*          → DPP hyperparameters
  ├── spatial_mcot.*     → MCoT thresholds
  ├── vlm.*              → model config
  ├── toll_rules.*       → billing table
  ├── database.*         → PostgreSQL URL
  ├── redis.*            → cache URL
  └── monitoring.*       → observability
```

### 15.2 Multi-gantry support

API loads **all** `config/gantry_*.yaml` files at startup. Each gantry has independent BEV map and config. `gantry_id` in requests selects the correct map.

### 15.3 Hyperparameter sensitivity

| Parameter | Effect if increased |
|---|---|
| `spf_dpp.quality_mixing_weight` (α) | More semantic, less diversity |
| `spf_dpp.diffusion_scale` (τ) | Smoother K_view, less viewpoint discrimination |
| `spatial_mcot.pose_similarity_threshold` (τ_s) | Stricter grounding, more retrieval failures |
| `spatial_mcot.max_tool_calls` | More VLM rounds, higher latency |

---

## 16. Deployment Topology

### 16.1 Recommended production layout

```
┌──────────────────── Gantry Edge Node ────────────────────┐
│  Camera ingest (RTSP) │ Sensor polling │ Frame buffers  │
│  Stage 1 (CPU)        │ Trigger service                 │
└────────────────────────────┬─────────────────────────────┘
                             │ HTTP/gRPC
                             ▼
┌──────────────────── GPU Inference Node ──────────────────┐
│  FastAPI + VLM (A100) │ Stage 2 + Exception Engine      │
│  BEV maps in memory   │ Redis queue (optional)          │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────── Back Office ─────────────────────────┐
│  PostgreSQL │ Toll billing │ Operator dashboard │ Audit   │
└──────────────────────────────────────────────────────────┘
```

### 16.2 Single-node development

All components on one machine with `MLFF_MOCK_VLM=1` — suitable for algorithm validation and CI.

---

## 17. Failure Modes and Degradation

| Failure | System behaviour |
|---|---|
| VLM timeout | Low-confidence JSON → REVIEW_REQUIRED |
| BEV query out of coverage | Error message to VLM; R_spatial = −1 |
| Missing BEV map at startup | Build on-the-fly from config |
| Unknown camera in frame buffer | Skipped in candidate construction |
| JSON parse failure | Fallback dict with `parse_error` discrepancy |
| GPU unavailable | Use mock VLM or escalate all transactions |
| Stopped vehicle detected | Safety freeze — never auto-bill |

**Design intent**: Fail toward human review, not incorrect billing.

---

## 18. Extension Points

| Extension | Where to implement |
|---|---|
| New exception type | Add to `ExceptionType`, detection rule, handler in `exception_engine.py` |
| New sensor modality | New dataclass + adapter in `adapters.py`; extend `SensorBundle` |
| Alternative VLM | Implement same `generate_async(conversation) → str` interface |
| Custom toll rules | Extend `_apply_toll_rules()` and YAML `toll_rules` |
| Persistent storage | Replace `transaction_store` dict with SQLAlchemy async session |
| Real dashboard feed | Replace mock hook with WebSocket client to `/v1/events` |
| ANPR pre-filter | Wire `ANPRAdapter` before Stage 1 to seed plate candidates |

---

## 19. Security Considerations

| Area | Recommendation |
|---|---|
| API authentication | Add JWT/API key middleware (not included in v1.0) |
| CORS | Restrict to operator dashboard origin |
| Frame data | Base64 images may contain PII (plates); encrypt in transit (TLS) |
| Config secrets | Database passwords in YAML — use env var substitution |
| VLM prompt injection | BEV queries parsed as structured JSON only; no shell execution |
| Audit trail | Persist `EvidenceManifest` and `retrieval_results` for disputes |

---

## Appendix A: File-to-Concern Mapping

| Concern | Primary files |
|---|---|
| Spatial index | `core/bev/map_builder.py`, `scripts/build_bev_map.py` |
| Frame selection | `core/dpp/spf_dpp.py`, `pipeline/stage1/macro_perception.py` |
| VLM reasoning | `pipeline/stage2/spatial_mcot.py`, `models/vlm_wrapper.py` |
| Pose retrieval | `pipeline/stage2/bev_retriever.py` |
| Exceptions | `exceptions/exception_engine.py` |
| HTTP API | `api/main.py`, `api/schemas/*` |
| Testing | `tests/integration/test_full_pipeline.py` |
| Operator UI | `dashboard/src/Dashboard.jsx` |

---

## Appendix B: Sequence Diagram (Full Transaction)

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant S1 as MacroPerception
    participant DPP as SPFDPPSelector
    participant Det as ExceptionDetector
    participant S2 as SpatialMCoTEngine
    participant VLM as VLMWrapper
    participant Ret as BEVRetriever
    participant Exc as ExceptionEngine
    participant WS as WebSocket Clients

    Client->>API: POST /v1/transaction/process
    API->>API: decode frames, build SensorBundle
    API->>S1: process(frame_buffer, sensors)
    S1->>S1: infer_query_type()
    S1->>DPP: select(candidates, query_type)
    DPP-->>S1: k keyframes
    S1-->>API: MacroPerceptionResult
    API->>Det: detect(sensors)
    Det-->>API: [ExceptionType, ...]
    API->>S2: process(keyframes, sensors, ...)
    loop MCoT rounds
        S2->>VLM: generate_async(messages)
        VLM-->>S2: response
        alt BEV query
            S2->>Ret: retrieve(bev_query)
            Ret-->>S2: RetrievalResult
        end
    end
    S2-->>API: TransactionDecision
    alt flagged + exception
        API->>Exc: resolve(exception, decision, ...)
        Exc->>VLM: sub-task calls
        Exc-->>API: ExceptionResolution
    end
    API->>API: update metrics, store
    API->>WS: broadcast(transaction)
    API-->>Client: TransactionResponse
```
