# MLFF-Vision

**EagleVision-Inspired Spatial Reasoning for Multi-Lane Free Flow Tolling**

MLFF-Vision is a production-oriented vehicle transaction processing system for **Multi-Lane Free Flow (MLFF)** toll plazas. It applies a dual-stage spatial reasoning pipeline — **SPF-DPP macro perception** followed by **BEV-grounded Spatial MCoT micro verification** — to automate toll decisions, resolve exceptions, and enforce spatial grounding so that every billing claim is tied to real camera evidence.

The system is inspired by EagleVision-style spatial reasoning but adapted for fixed gantry geometry: instead of per-scene SLAM, it uses pre-surveyed sensor poses and a static Bird's-Eye-View (BEV) map built once at installation time.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [Architecture Overview](#architecture-overview)
- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Pipeline Stages](#pipeline-stages)
- [Exception Handling](#exception-handling)
- [Dashboard](#dashboard)
- [Testing](#testing)
- [Performance Targets](#performance-targets)
- [Environment Variables](#environment-variables)
- [Deployment Notes](#deployment-notes)
- [Further Reading](#further-reading)
- [License](#license)

---

## Problem Statement

MLFF tolling requires sub-second decisions on every vehicle passing through a gantry at highway speed. Each transaction must:

1. **Identify** the vehicle (plate, class, axle count)
2. **Bill** correctly under jurisdiction rules
3. **Resolve exceptions** (partial plates, class mismatches, missing RFID, convoys, sensor disagreements) without blocking traffic
4. **Ground every claim** in verifiable camera evidence — not model hallucination

Traditional rule-based ANPR + sensor fusion fails on ambiguous cases. Pure VLM approaches hallucinate plates and classes without spatial constraints. MLFF-Vision combines:

- **Deterministic geometry** (BEV map, pose similarity, coverage masks)
- **Probabilistic diversity selection** (SPF-DPP over camera viewpoints)
- **Iterative VLM reasoning** (Spatial MCoT with tool-like BEV queries)
- **Domain-specific exception handlers** (targeted query sequences per exception type)

---

## Key Features

| Capability | Description |
|---|---|
| **Static BEV spatial index** | Pre-computed sensor poses, coverage mask, and viewpoint kernel `K_view` |
| **SPF-DPP keyframe selection** | Selects `k` frames balancing semantic relevance and geometric diversity |
| **Spatial MCoT verification** | VLM iteratively queries BEV poses; retrieval is enforced in code, not prompts |
| **Spatial grounding reward** | `R_spatial ∈ {0, -1}` penalises out-of-coverage pose queries |
| **Exception engine** | Eight exception types with specialised BEV query strategies |
| **FastAPI service** | REST + WebSocket endpoints for integration and live dashboard feed |
| **Mock VLM mode** | Full pipeline testing without GPU (`MLFF_MOCK_VLM=1`) |
| **Operator dashboard** | React UI for live transaction monitoring and exception breakdown |

---

## Architecture Overview

```
                    Vehicle Event (trigger + frame buffer + sensors)
                                      │
                                      ▼
                         ┌────────────────────────┐
                         │   ExceptionDetector    │──► query_type hint (Stage 1)
                         └────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 1: Macro Perception (target ~45 ms)                                 │
│  ─ infer query_type from sensors                                            │
│  ─ build CandidateFrame list from multi-camera buffer                       │
│  ─ SPF-DPP: semantic scores → L_dpp = Q·K_view·Q → greedy MAP → k frames   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 2: Spatial MCoT (target ~400 ms)                                     │
│  ─ VLM receives BEV diagram + keyframes + sensor context                    │
│  ─ Iterative loop: reason → BEV query → BEVRetriever → append frame         │
│  ─ Final JSON answer → EvidenceManifest → disposition                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                         ┌────────────┴────────────┐
                         │  REVIEW / SOFT_FLAG?    │
                         └────────────┬────────────┘
                                      │ yes + exception detected
                                      ▼
                         ┌────────────────────────┐
                         │    ExceptionEngine     │
                         │  (targeted BEV queries)│
                         └────────────────────────┘
                                      │
                                      ▼
              Disposition: AUTO_PROCESSED | SOFT_FLAG | REVIEW_REQUIRED
                                      │
                                      ▼
                    TransactionResponse + WebSocket broadcast
```

For mathematical details, see [mathematics.md](mathematics.md). For component-level design, see [architecture.md](architecture.md).

---

## Repository Structure

```
mlff-vision-repo/
├── api/
│   ├── main.py                 # FastAPI application, routes, pipeline orchestration
│   └── schemas/
│       ├── request.py          # TransactionRequest, CameraFramePayload
│       └── response.py         # TransactionResponse, metrics, health models
├── core/
│   ├── bev/
│   │   └── map_builder.py      # BEV map generation, K_view, coverage mask
│   ├── dpp/
│   │   └── spf_dpp.py          # Semantics-Perspective-Fusion DPP selector
│   └── sensors/
│       └── adapters.py         # RFID, LIDAR, loop adapters + MockSensorSuite
├── pipeline/
│   ├── stage1/
│   │   └── macro_perception.py # Stage 1 orchestrator, query_type inference
│   └── stage2/
│       ├── spatial_mcot.py     # Spatial MCoT engine, evidence manifest
│       └── bev_retriever.py    # BEV pose retrieval + R_spatial
├── exceptions/
│   └── exception_engine.py     # ExceptionDetector + ExceptionEngine handlers
├── models/
│   └── vlm_wrapper.py          # Async Qwen2.5-VL wrapper + mock mode
├── config/
│   └── gantry_template.yaml    # Gantry, camera, sensor, DPP, MCoT config
├── scripts/
│   └── build_bev_map.py        # One-time BEV map build CLI
├── dashboard/
│   └── src/Dashboard.jsx       # React operator monitoring UI
├── tests/
│   └── integration/
│       └── test_full_pipeline.py
├── requirements.txt
├── README.md
├── architecture.md
└── mathematics.md
```

---

## Prerequisites

| Component | Requirement |
|---|---|
| **Python** | 3.10+ recommended |
| **GPU (production VLM)** | NVIDIA GPU with ~18 GB VRAM (A100-class for Qwen2.5-VL-7B) |
| **GPU (development/testing)** | Not required — use mock VLM mode |
| **Node.js** | 18+ (dashboard only) |
| **PostgreSQL / Redis** | Configured in YAML; optional for basic API demo (in-memory store used) |

---

## Installation

```bash
# Clone or enter the repository
cd mlff-vision-repo

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Install Python dependencies
pip install -r requirements.txt
```

---

## Configuration

### 1. Gantry configuration

Copy the template and edit for your site:

```bash
cp config/gantry_template.yaml config/gantry_G001.yaml
```

Key sections in `config/gantry_<ID>.yaml`:

| Section | Purpose |
|---|---|
| `gantry` | ID, location, lane count, FPS, processing SLA |
| `cameras` | BEV pose, orientation, role, semantic weights, RTSP URLs |
| `lidar` / `rfid` / `inductive_loops` | Sensor positions and connectivity |
| `bev_map` | Physical dimensions, resolution, output paths |
| `spf_dpp` | Kernel parameters, keyframe budget, quality mixing |
| `spatial_mcot` | Pose similarity threshold, tool call limit, confidence thresholds |
| `vlm` | Model ID, device, timeout |
| `toll_rules` | Jurisdiction class table, surcharges |

### 2. BEV coordinate system

All spatial reasoning uses a shared 2D BEV frame:

- **Origin**: gantry centre (overhead)
- **x**: across the road (metres from left edge)
- **y**: along the road (negative = approach, positive = departure)
- **Orientation**: 0° = facing departure, 90° = left, 180° = approach, 270° = right

### 3. Build BEV map (once per gantry)

```bash
python scripts/build_bev_map.py --gantry config/gantry_G001.yaml

# Build all gantry configs
python scripts/build_bev_map.py --all

# Preview rendered BEV diagram
python scripts/build_bev_map.py --gantry config/gantry_G001.yaml --visualise
```

Outputs:

- `data/bev_maps/<ID>_bev.png` — rendered diagram for VLM context
- `data/pose_dbs/<ID>_poses.pkl` — pickled `BEVMap` with `K_view`, poses, coverage mask

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure gantry (see above)
cp config/gantry_template.yaml config/gantry_G001.yaml

# 3. Build BEV map
python scripts/build_bev_map.py --gantry config/gantry_G001.yaml

# 4. Run tests (no GPU required)
pytest tests/ -v

# 5. Start API server (mock VLM — no GPU)
MLFF_MOCK_VLM=1 uvicorn api.main:app --host 0.0.0.0 --port 8000

# 6. Health check
curl http://localhost:8000/health

# 7. Dashboard (optional — uses mock live data by default)
cd dashboard && npm install && npm run dev
```

---

## API Reference

Base URL: `http://localhost:8000`

### `GET /health`

Service health and loaded gantries.

```json
{
  "status": "ok",
  "vlm_loaded": true,
  "mock_mode": true,
  "gantries": ["G001"],
  "uptime_s": 1700000000.0
}
```

### `POST /v1/transaction/process`

Main pipeline endpoint. Runs Stage 1 + Stage 2 + optional exception resolution.

**Request body** (`TransactionRequest`):

| Field | Type | Required | Description |
|---|---|---|---|
| `transaction_id` | string | No | UUID generated if omitted |
| `gantry_id` | string | Yes | Must match a loaded gantry config |
| `lane` | int | Yes | Lane number (1-based) |
| `timestamp_ms` | int | Yes | Event timestamp (epoch ms) |
| `frames` | array | Yes | Base64-encoded camera frames |
| `rfid_data` | object | No | Transponder ID, declared class, signal strength |
| `sensor_readings` | object | No | LIDAR axle count, height, speed, etc. |
| `loop_signature` | object | No | Loop occupancy, estimated length, loop class |

**Example** (minimal):

```bash
curl -X POST http://localhost:8000/v1/transaction/process \
  -H "Content-Type: application/json" \
  -d '{
    "gantry_id": "G001",
    "lane": 1,
    "timestamp_ms": 1700000000000,
    "frames": [{
      "camera_id": "CAM_L1_FRONT",
      "timestamp_ms": 1700000000000,
      "image_b64": "<base64-jpeg>"
    }],
    "rfid_data": {
      "transponder_id": "7823-XXXX",
      "declared_class": 2
    },
    "sensor_readings": {
      "lidar_axle_count": 2,
      "lidar_height_m": 1.45
    }
  }'
```

**Response** (`TransactionResponse`):

| Field | Description |
|---|---|
| `plate_number` | Resolved plate (front or rear) |
| `vehicle_class` | Toll class 1–7 |
| `axle_count` | Visual axle count |
| `toll_amount_inr` | Computed toll in INR |
| `overall_confidence` | Min-confidence over grounded claims |
| `processing_status` | `AUTO_PROCESSED`, `SOFT_FLAG`, or `REVIEW_REQUIRED` |
| `exception_type` | e.g. `CLASS_MISMATCH`, `NO_TRANSPONDER` |
| `bev_queries_made` | Number of BEV retrievals in Stage 2 |
| `spatial_grounding_reward` | `0.0` (valid) or `-1.0` (violation) |
| `dpp_query_type` | Stage 1 query type used |
| `dpp_log_det` | log det of selected DPP submatrix |
| `stage1_latency_ms` / `stage2_latency_ms` / `total_latency_ms` | Timing breakdown |

### `GET /v1/transaction/{transaction_id}`

Retrieve a previously processed transaction from the in-memory store.

### `GET /v1/gantry/{gantry_id}/status`

Gantry health: sensor count, BEV loaded, `K_view` PSD check, coverage percentage, aggregate metrics.

### `GET /v1/metrics`

Prometheus-style aggregate counters: transactions, auto-process rate, latencies.

### `WS /v1/events`

WebSocket stream for dashboard integration. Broadcasts `{"type": "transaction", "data": {...}}` after each processed transaction. Sends periodic pings every 30 seconds.

---

## Pipeline Stages

### Stage 1: Macro Perception (~45 ms target)

**Module**: `pipeline/stage1/macro_perception.py`

1. **Query type inference** from sensor readings:
   - `class_verify` — RFID/LIDAR class mismatch → boost side axle cameras
   - `standard` — convoy (long loop signature) → widest coverage
   - `plate_read` — default → boost plate cameras

2. **Candidate construction** — flatten multi-camera frame buffer into `CandidateFrame` objects with semantic weights from camera role config.

3. **SPF-DPP selection** — select `k` keyframes maximising semantic relevance and viewpoint diversity via log-determinant maximisation on `L_dpp = Q · K_view · Q`.

### Stage 2: Spatial MCoT (~400 ms target)

**Module**: `pipeline/stage2/spatial_mcot.py`

1. Initialise conversation with BEV context text, sensor readings, BEV diagram image, and SPF-DPP keyframes.
2. **Reasoning loop** (up to `max_tool_calls + 2` rounds):
   - VLM generates text reasoning
   - If `{"bev_query": {...}}` detected → `BEVRetriever.retrieve()` → append real frame or grounding error
   - If final JSON detected → break
3. Build **EvidenceManifest** — every claim must cite a source camera.
4. Apply toll rules, compute `R_spatial`, determine disposition.

### Exception Engine (conditional)

**Module**: `exceptions/exception_engine.py`

Runs when exceptions are detected **and** disposition is `REVIEW_REQUIRED` or `SOFT_FLAG`. Routes to specialised handlers that issue targeted BEV query sequences (e.g. multi-angle plate search, side-view axle verification).

---

## Exception Handling

| Exception | Detection Signal | Handler Strategy | Auto-Resolution Target |
|---|---|---|---|
| `PLATE_PARTIAL` | Low plate confidence | Multi-angle zoom + temporal search | 78% |
| `CLASS_MISMATCH` | RFID class ≠ LIDAR axles | Side camera axle verification | 87% |
| `NO_TRANSPONDER` | Missing RFID read | VToll plate-only billing | 82% |
| `CONVOY` | Loop length > 8 m | Trajectory separation, multi-plate read | 74% |
| `SENSOR_DISAGREEMENT` | RFID/LIDAR/loop all disagree | Visual tiebreaker + trailer check | 80% |
| `LIFT_AXLE` | Fewer axles than expected + tall vehicle | Ground-contact analysis | 85% |
| `ARTICULATED` | Tractor-trailer pattern | Hitch + axle detection | 76% |
| `STOPPED_VEHICLE` | Loop occupancy > 5 s | Safety alert, freeze transaction | 100% (safety) |

**Disposition thresholds** (configurable in `spatial_mcot`):

| Confidence | Status |
|---|---|
| ≥ `auto_process_threshold` (default 0.88) | `AUTO_PROCESSED` |
| ≥ `soft_flag_threshold` (default 0.72) | `SOFT_FLAG` |
| Below soft threshold or unsupported claims | `REVIEW_REQUIRED` |

---

## Dashboard

The React dashboard (`dashboard/src/Dashboard.jsx`) provides:

- Live transaction feed with expandable DPP/MCoT diagnostics
- KPI strip: auto rate, exception resolution, review queue, avg latency
- BEV map visualiser with camera positions
- Exception breakdown by type
- Filters: All, Auto, Soft Flag, Review, Exceptions

**Note**: The dashboard currently generates mock transactions for demonstration. Wire it to `WS /v1/events` for production use.

```bash
cd dashboard
npm install
npm run dev
```

---

## Testing

All integration tests use `MockVLM` — no GPU required.

```bash
# Full test suite
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=. --cov-report=term-missing

# Specific test class
pytest tests/integration/test_full_pipeline.py::TestSPFDPP -v
```

**Test coverage areas**:

- BEV map: PSD of `K_view`, coordinate roundtrip, coverage mask
- SPF-DPP: frame selection, L-ensemble PSD, query-type semantic weighting
- BEV retriever: pose similarity, out-of-coverage failure, `R_spatial`
- Exception detector: class mismatch, no transponder, convoy, clean events
- Full pipeline: end-to-end clean car transaction with mock VLM

---

## Performance Targets

| Metric | Target |
|---|---|
| End-to-end latency | < 800 ms |
| Stage 1 (SPF-DPP) | ~45 ms |
| Stage 2 (Spatial MCoT) | ~400 ms |
| Auto-process rate | > 95% |
| Exception auto-resolution | > 82% |
| R_spatial violations | < 2% |
| GPU memory (VLM) | ~18 GB (A100, Qwen2.5-VL-7B) |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MLFF_MOCK_VLM` | `0` | Set to `1` to use deterministic mock VLM (no GPU) |

Additional configuration is loaded from gantry YAML files and optional `.env` (via `python-dotenv` in dependencies).

---

## Deployment Notes

### Production checklist

1. Survey gantry and enter accurate camera/sensor BEV poses in YAML
2. Run `build_bev_map.py` and verify `K_view` is PSD (`GET /v1/gantry/{id}/status`)
3. Deploy VLM on GPU; set `MLFF_MOCK_VLM=0`
4. Configure PostgreSQL and Redis URLs in gantry config for persistence (schema via SQLAlchemy/Alembic — extend as needed)
5. Connect RTSP streams and sensor adapters (`core/sensors/adapters.py`)
6. Set Prometheus port and Sentry DSN in `monitoring` config section
7. Run behind reverse proxy with TLS; restrict CORS in production

### Scaling considerations

- **VLM inference** is the bottleneck; use a dedicated GPU worker pool
- **Stage 1 (DPP)** is CPU-bound and fast; can run on edge compute at the gantry
- **BEV maps** are static and loaded once at startup — safe to cache in memory
- **Frame buffers** should be ring buffers per camera, keyed by transaction trigger

---

## Further Reading

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | Component design, data flows, integration points, deployment topology |
| [mathematics.md](mathematics.md) | Full mathematical specification: K_view, SPF-DPP, pose similarity, R_spatial |

---

## License

MIT
