"""
pipeline/stage2/spatial_mcot.py

Spatial Multimodal Chain-of-Thought Engine (Paper Section 3.3).

Implements the iterative micro verification loop:
  1. VLM receives BEV image + SPF-DPP keyframes + sensor context
  2. VLM reasons in text
  3. VLM issues BEV pose query → BEVRetriever → real frame
  4. Frame appended to VLM context → continue reasoning
  5. VLM terminates with structured JSON answer
  6. Evidence manifest assembled + R_spatial computed
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.bev.map_builder import BEVMap
from core.sensors.adapters import SensorBundle
from pipeline.stage2.bev_retriever import (
    BEVQuery, BEVRetriever, RetrievalResult,
    compute_spatial_grounding_reward,
)


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class EvidenceManifest:
    """
    Structured evidence record: every claim backed by a source camera.

    This is the operationalised spatial grounding principle —
    assertions without a supporting frame are automatically flagged.
    """
    plate_front: Optional[str] = None
    plate_front_cam: Optional[str] = None
    plate_front_conf: float = 0.0

    plate_rear: Optional[str] = None
    plate_rear_cam: Optional[str] = None
    plate_rear_conf: float = 0.0

    axle_count: Optional[int] = None
    axle_cam: Optional[str] = None
    axle_conf: float = 0.0

    vehicle_class: Optional[int] = None
    class_cam: Optional[str] = None
    class_conf: float = 0.0

    height_m: Optional[float] = None
    height_cam: Optional[str] = None

    rfid_transponder: Optional[str] = None
    discrepancies: List[str] = field(default_factory=list)
    reasoning_summary: str = ""

    def overall_confidence(self) -> float:
        confs = [c for c in [
            self.plate_front_conf if self.plate_front else None,
            self.axle_conf if self.axle_count else None,
            self.class_conf if self.vehicle_class else None,
        ] if c is not None]
        return min(confs) if confs else 0.0

    def unsupported_claims(self) -> List[str]:
        """Claims with no supporting camera frame."""
        issues = []
        if self.plate_front and not self.plate_front_cam:
            issues.append(f"plate_front='{self.plate_front}' has no source camera")
        if self.axle_count and not self.axle_cam:
            issues.append(f"axle_count={self.axle_count} has no source camera")
        if self.vehicle_class and not self.class_cam:
            issues.append(f"vehicle_class={self.vehicle_class} has no source camera")
        return issues


@dataclass
class TransactionDecision:
    """Final output of the full Stage 1 + Stage 2 pipeline."""
    transaction_id: str
    gantry_id: str
    lane: int
    timestamp_ms: int

    # Core fields
    plate_number: Optional[str] = None
    vehicle_class: Optional[int] = None
    axle_count: Optional[int] = None
    toll_amount_inr: float = 0.0

    # Quality signals
    overall_confidence: float = 0.0
    evidence: Optional[EvidenceManifest] = None
    spatial_grounding_reward: float = 0.0   # 0.0 = all grounded, -1.0 = violation
    bev_queries_made: int = 0
    retrieval_results: List[RetrievalResult] = field(default_factory=list)

    # Disposition
    processing_status: str = "PENDING"   # AUTO_PROCESSED | SOFT_FLAG | REVIEW_REQUIRED
    exception_type: Optional[str] = None
    exception_detail: str = ""

    # Timing
    stage1_latency_ms: float = 0.0
    stage2_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


# ─── BEV Context Builder ──────────────────────────────────────────────────────

def build_bev_context_text(bev_map: BEVMap) -> str:
    """
    Describe the BEV coordinate system and camera layout to the VLM.
    This replaces the BEV image description in the original EagleVision.
    """
    lines = [
        "BEV (Bird's-Eye-View) COORDINATE SYSTEM:",
        "  Origin = gantry centre overhead.",
        "  x = across road (metres). y = along road (metres).",
        "  y > 0 = departure side. y < 0 = approach side.",
        "  Orientation: 0°=facing departure, 90°=left, 180°=facing approach, 270°=right.",
        "",
        "AVAILABLE CAMERAS:",
        f"  {'Camera ID':<25} {'x':>6} {'y':>6} {'orient':>8}  Role",
        "  " + "─" * 60,
    ]
    for sid, pose in bev_map.sensor_poses.items():
        lines.append(
            f"  {sid:<25} {pose.bev_x:>6.1f} {pose.bev_y:>6.1f} "
            f"{pose.orient_deg:>7.0f}°  {pose.role}"
        )
    lines += [
        "",
        "TO REQUEST A CAMERA VIEW, output exactly:",
        '  {"bev_query": {"camera": "<id>", "x": <float>, "y": <float>, "r": <float>}}',
        "",
        "If the requested pose is outside coverage, you will receive an error.",
        "Do NOT repeat out-of-coverage queries.",
    ]
    return "\n".join(lines)


SYSTEM_PROMPT = """You are an MLFF (Multi-Lane Free Flow) toll verification system.
You reason spatially about vehicles using camera evidence and sensor data.

EVIDENCE RULES:
1. State which camera each claim comes from (plate_source_cam, axle_source_cam)
2. Never assert a plate you cannot clearly read — use null
3. Request side cameras before asserting axle count
4. Request zoom cameras if plate confidence < 0.85
5. Your overall_confidence must reflect your worst-supported claim

VEHICLE CLASSES:
  1=Motorcycle  2=Car/Van/Jeep  3=LCV/Minibus
  4=Bus/2-axle-truck  5=3-axle-truck  6=4-6-axle  7=Multi-axle

FINAL OUTPUT (required JSON format):
{
  "plate_number": "<string or null>",
  "plate_confidence": <0.0-1.0>,
  "plate_source_cam": "<camera_id or null>",
  "vehicle_class": <1-7>,
  "class_confidence": <0.0-1.0>,
  "class_source_cam": "<camera_id or null>",
  "axle_count": <int or null>,
  "axle_source_cam": "<camera_id or null>",
  "overall_confidence": <0.0-1.0>,
  "discrepancies": ["<list or empty>"],
  "reasoning_summary": "<2-3 sentences>"
}"""


# ─── The MCoT Engine ──────────────────────────────────────────────────────────

class SpatialMCoTEngine:
    """
    Stage 2 reasoning engine.

    Wraps the VLM in an iterative loop with BEV-grounded pose querying.
    Each query goes through real spatial similarity computation.
    """

    def __init__(self, vlm, bev_map: BEVMap, config: dict, toll_rules: dict):
        self.vlm = vlm
        self.bev_map = bev_map
        self.config = config
        self.toll_rules = toll_rules
        self.max_tool_calls = config.get("spatial_mcot", {}).get("max_tool_calls", 6)

    async def process(
        self,
        transaction_id: str,
        gantry_id: str,
        lane: int,
        timestamp_ms: int,
        keyframes: List[Any],            # CandidateFrame list from Stage 1
        frame_buffer: Dict[str, Any],
        sensors: SensorBundle,
        stage1_latency_ms: float = 0.0,
    ) -> TransactionDecision:
        """Main Stage 2 entry point."""
        t_start = time.monotonic()

        mcot_cfg = self.config.get("spatial_mcot", {})
        retriever = BEVRetriever(
            bev_map=self.bev_map,
            frame_buffer={k: [f] if not isinstance(v, list) else v
                          for k, v in frame_buffer.items()
                          for f in ([v] if not isinstance(v, list) else v)},
            tau_s=mcot_cfg.get("pose_similarity_threshold", 0.75),
            sigma_p=mcot_cfg.get("pose_sigma_p", 2.0),
            beta=mcot_cfg.get("pose_beta", 0.3),
        )

        # Actually pass proper frame buffer
        retriever.frame_buffer = frame_buffer

        # Build initial conversation
        bev_context = build_bev_context_text(self.bev_map)
        sensor_context = self._format_sensor_context(sensors)
        initial_images = [self.bev_map.bev_image] + [f.image for f in keyframes]

        initial_message = {
            "role": "user",
            "content": (
                f"{bev_context}\n\n"
                f"SENSOR READINGS:\n{sensor_context}\n\n"
                f"STAGE 1 (SPF-DPP) selected {len(keyframes)} keyframes:\n"
                + "\n".join(
                    f"  [{i+1}] {f.camera_id}  semantic_score={f.semantic_score:.3f}"
                    for i, f in enumerate(keyframes)
                ) +
                "\n\nIdentify this vehicle. Request additional views if needed. "
                "Then provide your final JSON answer."
            ),
            "images": initial_images,
        }

        messages = [initial_message]
        retrieval_log: List[RetrievalResult] = []
        final_parsed: Optional[dict] = None
        last_raw = ""

        # ── Reasoning loop ─────────────────────────────────────────────────
        for round_num in range(self.max_tool_calls + 2):
            response = await self.vlm.generate_async(messages)
            last_raw = response

            # Parse action type
            bev_query = self._extract_bev_query(response)
            final_json = self._extract_final_answer(response)

            if bev_query and len(retrieval_log) < self.max_tool_calls:
                # Execute BEV retrieval with real spatial similarity
                ret = retriever.retrieve(bev_query)
                retrieval_log.append(ret)

                messages.append({"role": "assistant", "content": response})

                if ret.success:
                    cam_pose = self.bev_map.sensor_poses[ret.retrieved_camera_id]
                    messages.append({
                        "role": "user",
                        "content": (
                            f"[BEV RETRIEVAL SUCCESS]\n"
                            f"Requested: ({bev_query.x:.1f}, {bev_query.y:.1f}, {bev_query.r:.0f}°)\n"
                            f"Retrieved: {ret.retrieved_camera_id} at "
                            f"({cam_pose.bev_x:.1f}, {cam_pose.bev_y:.1f}, {cam_pose.orient_deg:.0f}°)\n"
                            f"Spatial similarity: {ret.best_similarity:.4f} ≥ τₛ={retriever.tau_s}"
                        ),
                        "images": [ret.retrieved_frame] if ret.retrieved_frame is not None else [],
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": f"[BEV RETRIEVAL FAILED — SPATIAL GROUNDING VIOLATION]\n{ret.error_message}"
                    })
                continue

            elif final_json:
                final_parsed = final_json
                break

            else:
                # Text reasoning — continue
                messages.append({"role": "assistant", "content": response})
                if round_num == self.max_tool_calls:
                    messages.append({
                        "role": "user",
                        "content": "Please now provide your final JSON answer."
                    })

        if final_parsed is None:
            final_parsed = self._parse_response_fallback(last_raw)

        # ── Assemble result ────────────────────────────────────────────────
        evidence = self._build_evidence_manifest(final_parsed, sensors)
        r_spatial = compute_spatial_grounding_reward(retrieval_log)
        final_class, toll = self._apply_toll_rules(evidence, sensors)
        status = self._determine_disposition(evidence, mcot_cfg)

        stage2_latency = (time.monotonic() - t_start) * 1000

        return TransactionDecision(
            transaction_id=transaction_id,
            gantry_id=gantry_id,
            lane=lane,
            timestamp_ms=timestamp_ms,
            plate_number=evidence.plate_front or evidence.plate_rear,
            vehicle_class=final_class,
            axle_count=evidence.axle_count,
            toll_amount_inr=toll,
            overall_confidence=evidence.overall_confidence(),
            evidence=evidence,
            spatial_grounding_reward=r_spatial,
            bev_queries_made=len(retrieval_log),
            retrieval_results=retrieval_log,
            processing_status=status,
            exception_type=self._classify_exception(evidence, sensors),
            exception_detail=evidence.reasoning_summary,
            stage1_latency_ms=stage1_latency_ms,
            stage2_latency_ms=stage2_latency,
            total_latency_ms=stage1_latency_ms + stage2_latency,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _format_sensor_context(self, sensors: SensorBundle) -> str:
        lines = []
        if sensors.rfid:
            lines.append(f"  RFID: transponder={sensors.rfid.transponder_id}, "
                         f"declared_class={sensors.rfid.declared_class}")
        else:
            lines.append("  RFID: NO TRANSPONDER READ")
        if sensors.lidar:
            lines.append(f"  LIDAR: axle_count={sensors.lidar.axle_count}, "
                         f"height={sensors.lidar.height_m:.2f}m")
        if sensors.loop:
            lines.append(f"  Loop: length≈{sensors.loop.estimated_length_m:.1f}m, "
                         f"occupancy={sensors.loop.occupancy_ms}ms")
        return "\n".join(lines)

    def _extract_bev_query(self, text: str) -> Optional[BEVQuery]:
        match = re.search(r'\{"bev_query":\s*\{[^}]+\}\}', text)
        if match:
            try:
                data = json.loads(match.group())["bev_query"]
                return BEVQuery(
                    camera_name=data.get("camera", "auto"),
                    x=float(data.get("x", 0.0)),
                    y=float(data.get("y", 0.0)),
                    r=float(data.get("r", 180.0)),
                    reason=data.get("reason", ""),
                )
            except (json.JSONDecodeError, KeyError, ValueError):
                pass
        return None

    def _extract_final_answer(self, text: str) -> Optional[dict]:
        match = re.search(r'\{[^{}]*"overall_confidence"[^{}]*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return None

    def _parse_response_fallback(self, text: str) -> dict:
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            return {
                "plate_number": None, "plate_confidence": 0.0,
                "plate_source_cam": None, "vehicle_class": None,
                "class_confidence": 0.0, "class_source_cam": None,
                "axle_count": None, "axle_source_cam": None,
                "overall_confidence": 0.0, "discrepancies": ["parse_error"],
                "reasoning_summary": "JSON parse failed",
            }

    def _build_evidence_manifest(
        self, parsed: dict, sensors: SensorBundle
    ) -> EvidenceManifest:
        return EvidenceManifest(
            plate_front=parsed.get("plate_number"),
            plate_front_cam=parsed.get("plate_source_cam"),
            plate_front_conf=parsed.get("plate_confidence", 0.0),
            axle_count=parsed.get("axle_count"),
            axle_cam=parsed.get("axle_source_cam"),
            axle_conf=parsed.get("class_confidence", 0.0),
            vehicle_class=parsed.get("vehicle_class"),
            class_cam=parsed.get("class_source_cam"),
            class_conf=parsed.get("class_confidence", 0.0),
            rfid_transponder=sensors.rfid.transponder_id if sensors.rfid else None,
            discrepancies=parsed.get("discrepancies", []),
            reasoning_summary=parsed.get("reasoning_summary", ""),
        )

    def _apply_toll_rules(
        self, evidence: EvidenceManifest, sensors: SensorBundle
    ) -> Tuple[int, float]:
        rules = self.toll_rules
        declared_class = evidence.vehicle_class or 2
        visual_axles = evidence.axle_count

        axle_to_class = {1:1, 2:2, 3:5, 4:6, 5:6, 6:7}
        if visual_axles:
            visual_class = axle_to_class.get(visual_axles, declared_class)
            final_class = max(declared_class, visual_class)
        else:
            final_class = declared_class

        class_table = rules.get("class_table", {})
        toll = class_table.get(final_class, {}).get("toll_inr", 85)
        return final_class, float(toll)

    def _determine_disposition(self, evidence: EvidenceManifest, cfg: dict) -> str:
        auto_thresh = cfg.get("auto_process_threshold", 0.88)
        soft_thresh = cfg.get("soft_flag_threshold", 0.72)
        conf = evidence.overall_confidence()
        unsupported = evidence.unsupported_claims()

        if unsupported:
            return "REVIEW_REQUIRED"
        if evidence.discrepancies:
            return "REVIEW_REQUIRED" if conf < soft_thresh else "SOFT_FLAG"
        if conf >= auto_thresh:
            return "AUTO_PROCESSED"
        if conf >= soft_thresh:
            return "SOFT_FLAG"
        return "REVIEW_REQUIRED"

    def _classify_exception(
        self, evidence: EvidenceManifest, sensors: SensorBundle
    ) -> Optional[str]:
        if sensors.has_class_mismatch():
            return "CLASS_MISMATCH"
        if not sensors.rfid:
            return "NO_TRANSPONDER"
        if evidence.discrepancies:
            return "SENSOR_DISAGREEMENT"
        return None
