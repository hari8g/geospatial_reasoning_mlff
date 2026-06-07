"""api/schemas/response.py — Pydantic response models"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class TransactionResponse(BaseModel):
    transaction_id: str
    gantry_id: str
    lane: int
    timestamp_ms: int

    plate_number: Optional[str] = None
    vehicle_class: Optional[int] = None
    axle_count: Optional[int] = None
    toll_amount_inr: float = 0.0

    overall_confidence: float = 0.0
    processing_status: str = "PENDING"
    exception_type: Optional[str] = None
    exception_detail: str = ""

    bev_queries_made: int = 0
    spatial_grounding_reward: float = 0.0
    cameras_used: List[str] = []
    dpp_query_type: str = "standard"
    dpp_log_det: float = 0.0

    stage1_latency_ms: float = 0.0
    stage2_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


class GantryStatusResponse(BaseModel):
    gantry_id: str
    sensor_count: int
    bev_loaded: bool
    vlm_loaded: bool
    k_view_psd: bool
    coverage_pct: float
    metrics: Dict[str, Any]


class MetricsResponse(BaseModel):
    transactions_total: int = 0
    auto_processed: int = 0
    soft_flagged: int = 0
    review_required: int = 0
    exceptions_resolved: int = 0
    avg_latency_ms: float = 0.0
    stage1_avg_ms: float = 0.0
    stage2_avg_ms: float = 0.0


class HealthResponse(BaseModel):
    status: str
    vlm_loaded: bool
    mock_mode: bool
    gantries: List[str]
    uptime_s: float
