"""
api/main.py

FastAPI application for MLFF-Vision.

Endpoints:
  POST /v1/transaction/process     — Main pipeline (full Stage 1 + Stage 2)
  GET  /v1/transaction/{id}        — Retrieve stored decision
  GET  /v1/gantry/{id}/status      — Gantry health metrics
  GET  /v1/metrics                 — Prometheus-style metrics
  WS   /v1/events                  — Live transaction stream (dashboard feed)
  GET  /health                     — Service health check
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware

from api.schemas.request import TransactionRequest
from api.schemas.response import (
    TransactionResponse, GantryStatusResponse, MetricsResponse, HealthResponse
)
from core.bev.map_builder import BEVMap, BEVMapBuilder
from core.sensors.adapters import MockSensorSuite, SensorBundle
from exceptions.exception_engine import ExceptionDetector, ExceptionEngine
from models.vlm_wrapper import VLMWrapper
from pipeline.stage1.macro_perception import MacroPerception
from pipeline.stage2.spatial_mcot import SpatialMCoTEngine


# ─── Application State ────────────────────────────────────────────────────────

class AppState:
    vlm: Optional[VLMWrapper] = None
    bev_maps: Dict[str, BEVMap] = {}
    configs: Dict[str, dict] = {}
    transaction_store: Dict[str, dict] = {}
    ws_clients: List[WebSocket] = []
    metrics = {
        "transactions_total": 0,
        "auto_processed": 0,
        "soft_flagged": 0,
        "review_required": 0,
        "exceptions_resolved": 0,
        "avg_latency_ms": 0.0,
        "stage1_avg_ms": 0.0,
        "stage2_avg_ms": 0.0,
    }

state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await _startup()
    yield
    await _shutdown()


app = FastAPI(
    title="MLFF-Vision API",
    description="EagleVision-inspired spatial reasoning for MLFF tolling",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Startup / Shutdown ───────────────────────────────────────────────────────

async def _startup():
    print("[API] Starting MLFF-Vision...")

    # Load VLM (use mock_mode=True for testing without GPU)
    mock_mode = bool(int(
        __import__("os").environ.get("MLFF_MOCK_VLM", "0")
    ))
    state.vlm = VLMWrapper(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        device="cuda:0",
        timeout_ms=600,
        mock_mode=mock_mode,
    )
    await state.vlm.load()

    # Load all gantry configs and BEV maps
    config_dir = Path("config")
    for cfg_file in sorted(config_dir.glob("gantry_*.yaml")):
        await _load_gantry(cfg_file)

    print(f"[API] Ready — {len(state.bev_maps)} gantries loaded")


async def _load_gantry(cfg_file: Path):
    with open(cfg_file) as f:
        cfg = yaml.safe_load(f)
    gantry_id = cfg["gantry"]["id"]
    state.configs[gantry_id] = cfg

    pose_db = cfg["bev_map"]["pose_db_path"]
    if Path(pose_db).exists():
        bev_map = BEVMapBuilder.load(pose_db)
        print(f"  Loaded BEV map for {gantry_id} from {pose_db}")
    else:
        builder = BEVMapBuilder(str(cfg_file))
        bev_map = builder.build()
        builder.save(bev_map)

    state.bev_maps[gantry_id] = bev_map


async def _shutdown():
    for ws in state.ws_clients:
        try:
            await ws.close()
        except Exception:
            pass


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        vlm_loaded=state.vlm is not None,
        mock_mode=getattr(state.vlm, "mock_mode", False),
        gantries=list(state.bev_maps.keys()),
        uptime_s=time.time(),
    )


@app.post("/v1/transaction/process", response_model=TransactionResponse)
async def process_transaction(
    req: TransactionRequest,
    background_tasks: BackgroundTasks,
):
    """
    Main pipeline endpoint.

    Runs Stage 1 (SPF-DPP) + Stage 2 (Spatial MCoT) + Exception Engine
    on the provided camera frames and sensor readings.
    """
    if req.gantry_id not in state.bev_maps:
        raise HTTPException(404, f"Gantry '{req.gantry_id}' not configured")

    transaction_id = req.transaction_id or str(uuid.uuid4())
    bev_map = state.bev_maps[req.gantry_id]
    cfg = state.configs[req.gantry_id]

    # Decode frames from request
    frame_buffer = _decode_frame_buffer(req)

    # Build sensor bundle
    sensors = _build_sensor_bundle(req)

    # Stage 1: SPF-DPP macro perception
    macro = MacroPerception(bev_map, cfg)
    stage1_result = macro.process(frame_buffer, sensors)

    # Detect exceptions
    detector = ExceptionDetector(cfg)
    exceptions = detector.detect(sensors)

    # Stage 2: Spatial MCoT
    mcot = SpatialMCoTEngine(
        vlm=state.vlm,
        bev_map=bev_map,
        config=cfg,
        toll_rules=cfg.get("toll_rules", {}),
    )
    decision = await mcot.process(
        transaction_id=transaction_id,
        gantry_id=req.gantry_id,
        lane=req.lane,
        timestamp_ms=req.timestamp_ms,
        keyframes=stage1_result.keyframes,
        frame_buffer=frame_buffer,
        sensors=sensors,
        stage1_latency_ms=stage1_result.latency_ms,
    )

    # Exception resolution if needed
    if exceptions and decision.processing_status in ("REVIEW_REQUIRED", "SOFT_FLAG"):
        exc_engine = ExceptionEngine(
            vlm=state.vlm,
            bev_map=bev_map,
            toll_rules=cfg.get("toll_rules", {}),
            config=cfg,
        )
        resolution = await exc_engine.resolve(
            exc_type=exceptions[0],
            initial_decision=decision,
            frame_buffer=frame_buffer,
            sensors=sensors,
        )
        if resolution.resolved:
            decision.plate_number = resolution.plate_number or decision.plate_number
            decision.vehicle_class = resolution.vehicle_class or decision.vehicle_class
            decision.toll_amount_inr = resolution.toll_inr or decision.toll_amount_inr
            decision.overall_confidence = resolution.confidence
            decision.exception_type = exceptions[0].value
            decision.exception_detail = resolution.reasoning
            if resolution.confidence >= cfg.get("spatial_mcot", {}).get("auto_process_threshold", 0.88):
                decision.processing_status = "AUTO_PROCESSED"

    # Build response
    response = TransactionResponse(
        transaction_id=transaction_id,
        gantry_id=req.gantry_id,
        lane=req.lane,
        timestamp_ms=req.timestamp_ms,
        plate_number=decision.plate_number,
        vehicle_class=decision.vehicle_class,
        axle_count=decision.axle_count,
        toll_amount_inr=decision.toll_amount_inr,
        overall_confidence=decision.overall_confidence,
        processing_status=decision.processing_status,
        exception_type=decision.exception_type,
        exception_detail=decision.exception_detail,
        bev_queries_made=decision.bev_queries_made,
        spatial_grounding_reward=decision.spatial_grounding_reward,
        stage1_latency_ms=decision.stage1_latency_ms,
        stage2_latency_ms=decision.stage2_latency_ms,
        total_latency_ms=decision.total_latency_ms,
        dpp_query_type=stage1_result.query_type,
        dpp_log_det=stage1_result.dpp_result.log_det_selected if stage1_result.dpp_result else 0.0,
        cameras_used=stage1_result.dpp_result.selected_frames
            and [f.camera_id for f in stage1_result.dpp_result.selected_frames] or [],
    )

    state.transaction_store[transaction_id] = response.model_dump()
    _update_metrics(decision)
    background_tasks.add_task(_broadcast, response.model_dump())

    return response


@app.get("/v1/transaction/{transaction_id}", response_model=TransactionResponse)
async def get_transaction(transaction_id: str):
    if transaction_id not in state.transaction_store:
        raise HTTPException(404, f"Transaction '{transaction_id}' not found")
    return TransactionResponse(**state.transaction_store[transaction_id])


@app.get("/v1/gantry/{gantry_id}/status", response_model=GantryStatusResponse)
async def gantry_status(gantry_id: str):
    if gantry_id not in state.bev_maps:
        raise HTTPException(404, f"Gantry '{gantry_id}' not found")
    bev = state.bev_maps[gantry_id]
    return GantryStatusResponse(
        gantry_id=gantry_id,
        sensor_count=len(bev.sensor_poses),
        bev_loaded=True,
        vlm_loaded=state.vlm is not None,
        k_view_psd=bool(np.all(np.linalg.eigvalsh(bev.k_view) >= -1e-6)),
        coverage_pct=float(bev.coverage_mask.mean() * 100),
        metrics=state.metrics,
    )


@app.get("/v1/metrics", response_model=MetricsResponse)
async def metrics():
    return MetricsResponse(**state.metrics)


@app.websocket("/v1/events")
async def ws_events(ws: WebSocket):
    """Live transaction stream for dashboard."""
    await ws.accept()
    state.ws_clients.append(ws)
    try:
        while True:
            await asyncio.sleep(30)
            await ws.send_json({"type": "ping", "timestamp": time.time()})
    except WebSocketDisconnect:
        if ws in state.ws_clients:
            state.ws_clients.remove(ws)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _decode_frame_buffer(req: TransactionRequest) -> Dict[str, list]:
    """Decode base64 frames from request into numpy arrays."""
    import base64
    from PIL import Image as PILImage
    import io

    buffer: Dict[str, list] = {}
    for cam_frame in req.frames:
        data = base64.b64decode(cam_frame.image_b64)
        img = PILImage.open(io.BytesIO(data)).convert("RGB")
        arr = np.array(img)
        if cam_frame.camera_id not in buffer:
            buffer[cam_frame.camera_id] = []
        buffer[cam_frame.camera_id].append(arr)
    return buffer


def _build_sensor_bundle(req: TransactionRequest) -> SensorBundle:
    """Build SensorBundle from request payload."""
    from core.sensors.adapters import RFIDRead, LIDARRead, LoopRead, SensorStatus

    rfid = None
    if req.rfid_data:
        rfid = RFIDRead(
            transponder_id=req.rfid_data.get("transponder_id"),
            declared_class=req.rfid_data.get("declared_class"),
            account_id=req.rfid_data.get("account_id"),
            read_time_ms=req.timestamp_ms,
            signal_strength=req.rfid_data.get("signal_strength", 0.85),
            protocol=req.rfid_data.get("protocol", "DSRC_5.9GHz"),
        )

    lidar = None
    if req.sensor_readings:
        sr = req.sensor_readings
        lidar = LIDARRead(
            axle_count=sr.get("lidar_axle_count"),
            height_m=sr.get("lidar_height_m"),
            length_m=sr.get("lidar_length_m"),
            width_m=sr.get("lidar_width_m"),
            speed_kmh=sr.get("lidar_speed_kmh"),
            derived_class=None,
            confidence=sr.get("lidar_confidence", 0.9),
            point_count=sr.get("lidar_point_count", 5000),
        )

    loop = None
    if req.loop_signature:
        ls = req.loop_signature
        loop = LoopRead(
            triggered=True,
            occupancy_ms=ls.get("occupancy_ms", 200),
            estimated_length_m=ls.get("estimated_length_m", 4.5),
            estimated_speed_kmh=ls.get("estimated_speed_kmh", 90.0),
            loop_class=ls.get("loop_class"),
        )

    return SensorBundle(
        gantry_id=req.gantry_id,
        lane=req.lane,
        event_time_ms=req.timestamp_ms,
        rfid=rfid,
        lidar=lidar,
        loop=loop,
    )


def _update_metrics(decision):
    m = state.metrics
    m["transactions_total"] += 1
    n = m["transactions_total"]

    status = decision.processing_status
    if status == "AUTO_PROCESSED":
        m["auto_processed"] += 1
    elif status == "SOFT_FLAG":
        m["soft_flagged"] += 1
    else:
        m["review_required"] += 1

    if decision.exception_type and status == "AUTO_PROCESSED":
        m["exceptions_resolved"] += 1

    # Rolling averages
    m["avg_latency_ms"] = (m["avg_latency_ms"] * (n-1) + decision.total_latency_ms) / n
    m["stage1_avg_ms"] = (m["stage1_avg_ms"] * (n-1) + decision.stage1_latency_ms) / n
    m["stage2_avg_ms"] = (m["stage2_avg_ms"] * (n-1) + decision.stage2_latency_ms) / n


async def _broadcast(data: dict):
    dead = []
    for ws in state.ws_clients:
        try:
            await ws.send_json({"type": "transaction", "data": data})
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in state.ws_clients:
            state.ws_clients.remove(ws)
