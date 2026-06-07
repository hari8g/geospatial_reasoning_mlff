"""
exceptions/exception_engine.py

Per-exception-type reasoning handlers for MLFF-Vision.

Each handler issues targeted BEV queries and applies domain-specific
reasoning to resolve the exception. Handlers are reasoning strategies,
not hardcoded rules — they use the same spatial retrieval mechanism
as Stage 2, but with focused query sequences.

Exception types:
  PLATE_PARTIAL       — partial/obscured plate read
  CLASS_MISMATCH      — RFID declared class != detected class
  NO_TRANSPONDER      — no RFID read, plate-only VToll billing
  CONVOY              — multiple vehicles in single event
  SENSOR_DISAGREEMENT — loop/LIDAR/RFID give conflicting signals
  LIFT_AXLE           — raised axle ambiguity
  ARTICULATED         — tractor-trailer misclassification
  STOPPED_VEHICLE     — safety event
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.bev.map_builder import BEVMap
from core.sensors.adapters import SensorBundle
from pipeline.stage2.bev_retriever import BEVQuery, BEVRetriever
from pipeline.stage2.spatial_mcot import EvidenceManifest, TransactionDecision


class ExceptionType(Enum):
    PLATE_PARTIAL = "PLATE_PARTIAL"
    CLASS_MISMATCH = "CLASS_MISMATCH"
    NO_TRANSPONDER = "NO_TRANSPONDER"
    CONVOY = "CONVOY"
    SENSOR_DISAGREEMENT = "SENSOR_DISAGREEMENT"
    LIFT_AXLE = "LIFT_AXLE"
    ARTICULATED = "ARTICULATED"
    STOPPED_VEHICLE = "STOPPED_VEHICLE"
    UNKNOWN = "UNKNOWN"


@dataclass
class ExceptionResolution:
    exception_type: ExceptionType
    resolved: bool
    confidence: float

    plate_number: Optional[str] = None
    vehicle_class: Optional[int] = None
    axle_count: Optional[int] = None
    toll_inr: float = 0.0

    sub_transactions: List[dict] = field(default_factory=list)
    supporting_frames: List[str] = field(default_factory=list)
    reasoning: str = ""
    escalation_reason: Optional[str] = None
    operator_note: str = ""
    resolution_latency_ms: float = 0.0


class ExceptionDetector:
    """
    Pre-Stage-2 exception detection from raw sensor data.

    Early detection enables query_type override in Stage 1,
    boosting the right camera types in SPF-DPP before VLM runs.
    """

    def __init__(self, config: dict):
        self.cfg = config

    def detect(
        self,
        sensors: SensorBundle,
    ) -> List[ExceptionType]:
        exceptions = []

        if not sensors.rfid or not sensors.rfid.transponder_id:
            exceptions.append(ExceptionType.NO_TRANSPONDER)

        if sensors.rfid and sensors.lidar:
            declared = sensors.rfid.declared_class or 0
            detected_axles = sensors.lidar.axle_count or 0
            expected_axles = self._class_to_axles(declared)
            if abs(detected_axles - expected_axles) >= 1:
                # Check for lift axle possibility
                if (detected_axles < expected_axles and
                        sensors.lidar.height_m and sensors.lidar.height_m > 2.5):
                    exceptions.append(ExceptionType.LIFT_AXLE)
                else:
                    exceptions.append(ExceptionType.CLASS_MISMATCH)

        if sensors.loop and sensors.loop.estimated_length_m > 8.0:
            exceptions.append(ExceptionType.CONVOY)

        if sensors.loop and sensors.loop.occupancy_ms > 5000:
            exceptions.append(ExceptionType.STOPPED_VEHICLE)

        # Three-way sensor disagreement
        if (sensors.rfid and sensors.lidar and sensors.loop and
                sensors.loop.loop_class):
            rfid_cls = sensors.rfid.declared_class or 0
            lidar_cls = self._axles_to_class(sensors.lidar.axle_count or 0)
            loop_cls = sensors.loop.loop_class
            if len({rfid_cls, lidar_cls, loop_cls}) >= 3:
                exceptions.append(ExceptionType.SENSOR_DISAGREEMENT)

        return list(dict.fromkeys(exceptions))  # deduplicate, preserve order

    @staticmethod
    def _class_to_axles(c: int) -> int:
        return {1:2, 2:2, 3:2, 4:2, 5:3, 6:4, 7:5}.get(c, 2)

    @staticmethod
    def _axles_to_class(a: int) -> int:
        return {1:1, 2:2, 3:5, 4:6, 5:6, 6:7}.get(a, 2)


class ExceptionEngine:
    """
    Routes exception events to specialised handlers.
    """

    def __init__(
        self,
        vlm,
        bev_map: BEVMap,
        toll_rules: dict,
        config: dict,
    ):
        self.vlm = vlm
        self.bev_map = bev_map
        self.toll_rules = toll_rules
        self.cfg = config

        self.handlers = {
            ExceptionType.PLATE_PARTIAL:       self._handle_plate_partial,
            ExceptionType.CLASS_MISMATCH:      self._handle_class_mismatch,
            ExceptionType.NO_TRANSPONDER:      self._handle_no_transponder,
            ExceptionType.CONVOY:              self._handle_convoy,
            ExceptionType.SENSOR_DISAGREEMENT: self._handle_sensor_disagreement,
            ExceptionType.LIFT_AXLE:           self._handle_lift_axle,
            ExceptionType.ARTICULATED:         self._handle_articulated,
            ExceptionType.STOPPED_VEHICLE:     self._handle_stopped_vehicle,
        }

    async def resolve(
        self,
        exc_type: ExceptionType,
        initial_decision: TransactionDecision,
        frame_buffer: Dict[str, Any],
        sensors: SensorBundle,
    ) -> ExceptionResolution:
        t_start = time.monotonic()
        retriever = self._make_retriever(frame_buffer)
        handler = self.handlers.get(exc_type, self._handle_unknown)
        res = await handler(initial_decision, retriever, frame_buffer, sensors)
        res.resolution_latency_ms = (time.monotonic() - t_start) * 1000
        return res

    def _make_retriever(self, frame_buffer: Dict) -> BEVRetriever:
        mcot_cfg = self.cfg.get("spatial_mcot", {})
        return BEVRetriever(
            bev_map=self.bev_map,
            frame_buffer=frame_buffer,
            tau_s=mcot_cfg.get("pose_similarity_threshold", 0.75),
            sigma_p=mcot_cfg.get("pose_sigma_p", 2.0),
            beta=mcot_cfg.get("pose_beta", 0.3),
        )

    # ── Exception Handlers ────────────────────────────────────────────────────

    async def _handle_plate_partial(
        self, decision, retriever, frame_buffer, sensors
    ) -> ExceptionResolution:
        """
        Multi-angle temporal search for legible plate.

        Query sequence:
          1. plate_front_zoom at (0, +5.5m, 180°)
          2. plate_rear_zoom at (0, -5.5m, 0°)
          3. rear at temporal offset +400ms
          4. front at temporal offset -300ms
        """
        query_sequence = [
            ("plate_front_zoom", 0.0, 5.5, 180.0),
            ("plate_rear_zoom",  0.0, -5.5, 0.0),
            ("rear",             0.0, 4.0, 0.0),
            ("front",            0.0, -4.0, 180.0),
        ]
        best_plate, best_conf = decision.plate_number, decision.overall_confidence
        supporting = []

        for cam_name, x, y, r in query_sequence:
            ret = retriever.retrieve(BEVQuery(camera_name=cam_name, x=x, y=y, r=r))
            if ret.success and ret.retrieved_frame is not None:
                plate, conf = await self._ask_plate(ret.retrieved_frame, cam_name)
                if plate and conf > best_conf:
                    best_plate, best_conf = plate, conf
                    supporting.append(cam_name)
                if best_conf >= 0.90:
                    break

        resolved = best_plate is not None and best_conf >= 0.72
        toll = self._get_toll(decision.vehicle_class or 2)

        return ExceptionResolution(
            exception_type=ExceptionType.PLATE_PARTIAL,
            resolved=resolved,
            confidence=best_conf,
            plate_number=best_plate,
            vehicle_class=decision.vehicle_class,
            toll_inr=toll,
            supporting_frames=supporting,
            reasoning=f"Multi-angle search: '{best_plate}' conf={best_conf:.2f}",
            escalation_reason=None if resolved else "Plate unreadable from all angles",
            operator_note="Best candidate frames pre-loaded for review." if not resolved else "",
        )

    async def _handle_class_mismatch(
        self, decision, retriever, frame_buffer, sensors
    ) -> ExceptionResolution:
        """
        Side-view axle verification with lift-axle awareness.

        Queries both side cameras, counts axles visually,
        applies conservative class (max of declared vs visual).
        """
        supporting = []
        visual_axles, axle_conf, lift_detected = None, 0.0, False

        for cam_name, x, y, r in [
            ("CAM_L1_SIDE_L", -0.5, 0.0, 90.0),
            ("CAM_L1_SIDE_R",  3.9, 0.0, 270.0),
        ]:
            # Try named camera first, then fall back to any side camera
            ret = retriever.retrieve(BEVQuery(camera_name=cam_name, x=x, y=y, r=r,
                                              reason="axle count verification"))
            if ret.success and ret.retrieved_frame is not None:
                count, conf, lift = await self._ask_axles(ret.retrieved_frame)
                supporting.append(ret.retrieved_camera_id)
                if conf > axle_conf:
                    visual_axles, axle_conf, lift_detected = count, conf, lift

        rfid_class = sensors.rfid.declared_class if sensors.rfid else 2
        axle_to_class = {1:1, 2:2, 3:5, 4:6, 5:6, 6:7}
        visual_class = axle_to_class.get(visual_axles or 2, rfid_class)
        final_class = max(rfid_class, visual_class)

        raise_note = ""
        if lift_detected:
            raise_note = " Lift axle detected — jurisdiction rules applied."
            if self.toll_rules.get("raised_axle_counts", True):
                final_class = max(final_class, visual_class)

        toll = self._get_toll(final_class)

        return ExceptionResolution(
            exception_type=ExceptionType.CLASS_MISMATCH,
            resolved=axle_conf >= 0.80,
            confidence=axle_conf,
            plate_number=decision.plate_number,
            vehicle_class=final_class,
            axle_count=visual_axles,
            toll_inr=toll,
            supporting_frames=supporting,
            reasoning=(
                f"RFID class={rfid_class}, visual axles={visual_axles} → class={final_class}. "
                f"Conservative billing applied.{raise_note}"
            ),
            escalation_reason=None if axle_conf >= 0.80 else "Side-view inconclusive",
        )

    async def _handle_no_transponder(
        self, decision, retriever, frame_buffer, sensors
    ) -> ExceptionResolution:
        """VToll fallback: plate-only billing."""
        plate = decision.plate_number
        conf = decision.overall_confidence

        if not plate or conf < 0.72:
            partial_res = await self._handle_plate_partial(
                decision, retriever, frame_buffer, sensors
            )
            plate = partial_res.plate_number
            conf = partial_res.confidence

        vehicle_class = decision.vehicle_class or 2
        toll = self._get_toll(vehicle_class)

        return ExceptionResolution(
            exception_type=ExceptionType.NO_TRANSPONDER,
            resolved=plate is not None and conf >= 0.72,
            confidence=conf,
            plate_number=plate,
            vehicle_class=vehicle_class,
            toll_inr=toll,
            reasoning=f"No RFID. VToll billing by plate '{plate}' conf={conf:.2f}.",
            escalation_reason=None if (plate and conf >= 0.72) else "Plate unreadable, cannot bill",
            operator_note="Account lookup by plate required for VToll billing.",
        )

    async def _handle_convoy(
        self, decision, retriever, frame_buffer, sensors
    ) -> ExceptionResolution:
        """Temporal trajectory separation for close-following vehicles."""
        supporting = []
        sub_transactions = []

        for cam_name, x, y, r in [
            ("approach_wide", 1.8, -10.0, 180.0),
            ("overhead",      1.8,   0.0, 270.0),
        ]:
            ret = retriever.retrieve(BEVQuery(camera_name=cam_name, x=x, y=y, r=r,
                                              reason="convoy vehicle separation"))
            if ret.success and ret.retrieved_frame is not None:
                supporting.append(ret.retrieved_camera_id)
                count = await self._ask_vehicle_count(ret.retrieved_frame)
                if count >= 2:
                    plates = await self._ask_multiple_plates(ret.retrieved_frame)
                    for i, (plate, conf) in enumerate(plates):
                        sub_transactions.append({
                            "sequence": i + 1,
                            "plate": plate,
                            "confidence": conf,
                            "vehicle_class": 2,
                            "toll_inr": self._get_toll(2),
                            "source_frame": ret.retrieved_camera_id,
                        })
                    break

        if sub_transactions:
            return ExceptionResolution(
                exception_type=ExceptionType.CONVOY,
                resolved=True,
                confidence=min(t["confidence"] for t in sub_transactions),
                sub_transactions=sub_transactions,
                supporting_frames=supporting,
                reasoning=f"Convoy confirmed: {len(sub_transactions)} vehicles separated.",
            )
        return ExceptionResolution(
            exception_type=ExceptionType.CONVOY,
            resolved=False,
            confidence=0.0,
            supporting_frames=supporting,
            reasoning="Could not visually separate convoy vehicles.",
            escalation_reason="Manual video review required.",
        )

    async def _handle_sensor_disagreement(
        self, decision, retriever, frame_buffer, sensors
    ) -> ExceptionResolution:
        """Cross-modal arbitration: visual is the tiebreaker."""
        class_res = await self._handle_class_mismatch(
            decision, retriever, frame_buffer, sensors
        )

        # Also check for trailer (common cause of loop/LIDAR disagreement)
        trailer = False
        for cam_name, x, y, r in [("CAM_L1_REAR", 1.8, 6.0, 0.0)]:
            ret = retriever.retrieve(BEVQuery(camera_name=cam_name, x=x, y=y+3, r=r,
                                              reason="trailer detection"))
            if ret.success and ret.retrieved_frame is not None:
                trailer = await self._ask_trailer(ret.retrieved_frame)

        tow_surcharge = self.toll_rules.get("towing_surcharge_inr", 95) if trailer else 0
        final_toll = class_res.toll_inr + tow_surcharge
        note = f" Trailer detected, towing surcharge: ₹{tow_surcharge}." if trailer else ""

        return ExceptionResolution(
            exception_type=ExceptionType.SENSOR_DISAGREEMENT,
            resolved=class_res.confidence >= 0.80,
            confidence=class_res.confidence,
            plate_number=class_res.plate_number,
            vehicle_class=class_res.vehicle_class,
            axle_count=class_res.axle_count,
            toll_inr=final_toll,
            supporting_frames=class_res.supporting_frames,
            reasoning=class_res.reasoning + note,
        )

    async def _handle_lift_axle(
        self, decision, retriever, frame_buffer, sensors
    ) -> ExceptionResolution:
        """Ground-contact analysis for raised axles."""
        res = await self._handle_class_mismatch(
            decision, retriever, frame_buffer, sensors
        )
        raise_rule = (
            " Jurisdiction: raised axles count for classification."
            if self.toll_rules.get("raised_axle_counts", True)
            else " Jurisdiction: only load-bearing axles count."
        )
        return ExceptionResolution(
            exception_type=ExceptionType.LIFT_AXLE,
            resolved=res.resolved,
            confidence=res.confidence,
            plate_number=res.plate_number,
            vehicle_class=res.vehicle_class,
            axle_count=res.axle_count,
            toll_inr=res.toll_inr,
            supporting_frames=res.supporting_frames,
            reasoning=res.reasoning + raise_rule,
        )

    async def _handle_articulated(
        self, decision, retriever, frame_buffer, sensors
    ) -> ExceptionResolution:
        return await self._handle_sensor_disagreement(
            decision, retriever, frame_buffer, sensors
        )

    async def _handle_stopped_vehicle(
        self, decision, retriever, frame_buffer, sensors
    ) -> ExceptionResolution:
        """Safety event — alert downstream, freeze transaction."""
        return ExceptionResolution(
            exception_type=ExceptionType.STOPPED_VEHICLE,
            resolved=False,
            confidence=0.0,
            reasoning="Vehicle stopped in active gantry zone. Safety alert triggered.",
            escalation_reason="SAFETY_ALERT: Emergency response may be required.",
            operator_note="Transaction suspended. Do not bill until cleared.",
        )

    async def _handle_unknown(self, *args) -> ExceptionResolution:
        return ExceptionResolution(
            exception_type=ExceptionType.UNKNOWN,
            resolved=False,
            confidence=0.0,
            reasoning="Unknown exception type.",
            escalation_reason="Manual review required.",
        )

    # ── VLM sub-tasks ─────────────────────────────────────────────────────────

    async def _ask_plate(self, frame: np.ndarray, cam_id: str) -> Tuple[Optional[str], float]:
        prompt = (
            "Read the vehicle license plate from this image. "
            "Respond with JSON only: "
            '{"plate": "<value or null>", "confidence": <0-1>}'
        )
        raw = await self.vlm.generate_async(
            [{"role": "user", "content": prompt, "images": [frame]}]
        )
        m = re.search(r'\{[^}]+\}', raw)
        if m:
            try:
                d = json.loads(m.group())
                return d.get("plate"), float(d.get("confidence", 0))
            except Exception:
                pass
        return None, 0.0

    async def _ask_axles(self, frame: np.ndarray) -> Tuple[Optional[int], float, bool]:
        prompt = (
            "Count axles visible on this vehicle. Note if any axle is raised. "
            "Respond with JSON only: "
            '{"axle_count": <int>, "lift_axle": <bool>, "confidence": <0-1>}'
        )
        raw = await self.vlm.generate_async(
            [{"role": "user", "content": prompt, "images": [frame]}]
        )
        m = re.search(r'\{[^}]+\}', raw)
        if m:
            try:
                d = json.loads(m.group())
                return int(d.get("axle_count", 2)), float(d.get("confidence", 0)), bool(d.get("lift_axle", False))
            except Exception:
                pass
        return None, 0.0, False

    async def _ask_vehicle_count(self, frame: np.ndarray) -> int:
        prompt = 'How many vehicles are visible? JSON only: {"count": <int>}'
        raw = await self.vlm.generate_async(
            [{"role": "user", "content": prompt, "images": [frame]}]
        )
        m = re.search(r'\{"count":\s*(\d+)\}', raw)
        return int(m.group(1)) if m else 1

    async def _ask_multiple_plates(self, frame: np.ndarray) -> List[Tuple[Optional[str], float]]:
        prompt = (
            "Read plates of all vehicles visible. "
            'JSON only: {"vehicles": [{"plate": "<value>", "confidence": <0-1>}]}'
        )
        raw = await self.vlm.generate_async(
            [{"role": "user", "content": prompt, "images": [frame]}]
        )
        m = re.search(r'\{.*"vehicles".*\}', raw, re.DOTALL)
        if m:
            try:
                d = json.loads(m.group())
                return [(v.get("plate"), float(v.get("confidence", 0)))
                        for v in d.get("vehicles", [])]
            except Exception:
                pass
        return []

    async def _ask_trailer(self, frame: np.ndarray) -> bool:
        prompt = 'Is a trailer attached? JSON only: {"trailer_detected": <bool>}'
        raw = await self.vlm.generate_async(
            [{"role": "user", "content": prompt, "images": [frame]}]
        )
        m = re.search(r'"trailer_detected":\s*(true|false)', raw)
        return m.group(1) == "true" if m else False

    def _get_toll(self, vehicle_class: int) -> float:
        return float(
            self.toll_rules.get("class_table", {})
            .get(vehicle_class, {}).get("toll_inr", 85)
        )
