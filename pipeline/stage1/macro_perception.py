"""
pipeline/stage1/macro_perception.py

Stage 1 orchestrator: Macro Perception via SPF-DPP.

Given the raw event frame buffer and sensor readings, this module:
  1. Determines the optimal query_type from sensor data
  2. Builds CandidateFrame list from the frame buffer
  3. Runs SPF-DPP to select k keyframes
  4. Returns selected keyframes with DPP diagnostics
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.bev.map_builder import BEVMap, SensorPose
from core.dpp.spf_dpp import CandidateFrame, DPPResult, SPFDPPSelector
from core.sensors.adapters import SensorBundle


@dataclass
class MacroPerceptionResult:
    """Output of Stage 1."""
    keyframes: List[CandidateFrame]
    dpp_result: DPPResult
    query_type: str
    candidate_count: int
    latency_ms: float


def infer_query_type(sensors: SensorBundle) -> str:
    """
    Determine query_type from sensor readings BEFORE frame selection.

    This allows SPF-DPP to weight cameras appropriately for the
    anticipated exception type — improving initial evidence quality.
    """
    if sensors.rfid and sensors.lidar:
        declared = sensors.rfid.declared_class or 0
        detected = sensors.lidar.axle_count or 0
        expected = {1:2, 2:2, 3:2, 4:2, 5:3, 6:4, 7:5}.get(declared, 2)
        if abs(detected - expected) >= 1:
            return "class_verify"   # Side cameras boosted

    if sensors.loop and sensors.loop.estimated_length_m > 8.0:
        return "standard"           # Convoy: need widest coverage

    return "plate_read"             # Default: plate cameras boosted


class MacroPerception:
    """
    Stage 1 processor.

    Wraps SPF-DPP with event buffer management and query_type inference.
    """

    def __init__(self, bev_map: BEVMap, config: dict):
        self.bev_map = bev_map
        self.config = config
        dpp_cfg = config.get("spf_dpp", {})
        self.selector = SPFDPPSelector(
            k_view=bev_map.k_view,
            keyframe_budget=dpp_cfg.get("keyframe_budget", 10),
            quality_mixing_weight=dpp_cfg.get("quality_mixing_weight", 0.5),
            semantic_temperature=dpp_cfg.get("semantic_temperature", 1.0),
        )

    def process(
        self,
        frame_buffer: Dict[str, List[np.ndarray]],
        sensors: SensorBundle,
        timestamps: Optional[Dict[str, List[int]]] = None,
    ) -> MacroPerceptionResult:
        """
        Main Stage 1 entry point.

        Args:
            frame_buffer: camera_id → list of numpy frames
            sensors: sensor bundle for query_type inference
            timestamps: camera_id → list of frame timestamps (ms)

        Returns:
            MacroPerceptionResult with k selected keyframes
        """
        t_start = time.monotonic()

        query_type = infer_query_type(sensors)
        candidates = self._build_candidates(frame_buffer, timestamps)

        if not candidates:
            return MacroPerceptionResult(
                keyframes=[], dpp_result=None,
                query_type=query_type, candidate_count=0,
                latency_ms=(time.monotonic() - t_start) * 1000,
            )

        dpp_result = self.selector.select(candidates, query_type=query_type)

        return MacroPerceptionResult(
            keyframes=dpp_result.selected_frames,
            dpp_result=dpp_result,
            query_type=query_type,
            candidate_count=len(candidates),
            latency_ms=(time.monotonic() - t_start) * 1000,
        )

    def _build_candidates(
        self,
        frame_buffer: Dict[str, List[np.ndarray]],
        timestamps: Optional[Dict[str, List[int]]],
    ) -> List[CandidateFrame]:
        """Convert raw frame buffer to CandidateFrame list."""
        candidates = []
        sensor_order = self.bev_map.sensor_order

        for cam_id, frames in frame_buffer.items():
            if cam_id not in self.bev_map.sensor_poses:
                continue

            pose = self.bev_map.sensor_poses[cam_id]
            sensor_idx = sensor_order.index(cam_id) if cam_id in sensor_order else 0
            cam_timestamps = (timestamps or {}).get(cam_id, [0] * len(frames))

            for i, (frame, ts) in enumerate(zip(frames, cam_timestamps)):
                candidates.append(CandidateFrame(
                    frame_id=f"{cam_id}_t{ts}",
                    camera_id=cam_id,
                    timestamp_ms=ts,
                    image=frame,
                    plate_weight=pose.plate_weight,
                    axle_weight=pose.axle_weight,
                    class_weight=pose.class_weight,
                    sensor_idx=sensor_idx,
                ))

        return candidates
