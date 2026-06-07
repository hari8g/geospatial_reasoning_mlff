"""api/schemas/request.py — Pydantic request models"""
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class CameraFramePayload(BaseModel):
    camera_id: str
    timestamp_ms: int
    image_b64: str = Field(..., description="Base64-encoded JPEG/PNG")


class TransactionRequest(BaseModel):
    transaction_id: Optional[str] = None
    gantry_id: str
    lane: int
    timestamp_ms: int
    frames: List[CameraFramePayload]
    rfid_data: Optional[Dict[str, Any]] = None
    sensor_readings: Optional[Dict[str, Any]] = None
    loop_signature: Optional[Dict[str, Any]] = None

    class Config:
        json_schema_extra = {"example": {
            "gantry_id": "G001", "lane": 2,
            "timestamp_ms": 1700000000000,
            "frames": [{"camera_id": "CAM_L1_FRONT",
                        "timestamp_ms": 1700000000000, "image_b64": "<base64>"}],
            "rfid_data": {"transponder_id": "7823-XXXX", "declared_class": 2},
            "sensor_readings": {"lidar_axle_count": 2, "lidar_height_m": 1.45},
            "loop_signature": {"estimated_length_m": 4.5, "occupancy_ms": 150},
        }}
