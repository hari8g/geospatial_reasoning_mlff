"""
core/sensors/adapters.py

Sensor adapters for MLFF hardware integration.
Each adapter is an async context manager that reads from its sensor
and normalises output to a common SensorReading dataclass.

Adapters:
  RFIDAdapter      — DSRC/UHF transponder reads
  LIDARAdapter     — Velodyne/Ouster 3D point cloud → axle/height
  LoopAdapter      — Inductive loop detector (SNMP)
  ANPRAdapter      — ANPR camera OCR (pre-processing stage)
  MockSensorSuite  — Test doubles for all sensors (no hardware needed)
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Any


class SensorStatus(Enum):
    OK = "ok"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    TIMEOUT = "timeout"


@dataclass
class RFIDRead:
    transponder_id: Optional[str]
    declared_class: Optional[int]    # 1-7 vehicle class
    account_id: Optional[str]
    read_time_ms: int
    signal_strength: float           # 0-1
    protocol: str                    # DSRC_5.9GHz | UHF_EPC_Gen2
    status: SensorStatus = SensorStatus.OK


@dataclass
class LIDARRead:
    axle_count: Optional[int]
    height_m: Optional[float]
    length_m: Optional[float]
    width_m: Optional[float]
    speed_kmh: Optional[float]
    derived_class: Optional[int]     # Class inferred from dimensions
    confidence: float                # 0-1
    point_count: int
    status: SensorStatus = SensorStatus.OK


@dataclass
class LoopRead:
    triggered: bool
    occupancy_ms: int                # How long vehicle was over loop
    estimated_length_m: float
    estimated_speed_kmh: float
    loop_class: Optional[int]        # Coarse class from loop signature
    status: SensorStatus = SensorStatus.OK


@dataclass
class SensorBundle:
    """All sensor readings for a single vehicle event."""
    gantry_id: str
    lane: int
    event_time_ms: int
    rfid: Optional[RFIDRead] = None
    lidar: Optional[LIDARRead] = None
    loop: Optional[LoopRead] = None
    raw_anpr: Optional[str] = None   # Pre-MLFF ANPR result (may be low-confidence)

    def has_class_mismatch(self) -> bool:
        if not self.rfid or not self.lidar:
            return False
        expected = _class_to_axles(self.rfid.declared_class or 0)
        actual = self.lidar.axle_count or 0
        return abs(actual - expected) >= 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rfid": {
                "transponder_id": self.rfid.transponder_id if self.rfid else None,
                "declared_class": self.rfid.declared_class if self.rfid else None,
            } if self.rfid else None,
            "lidar_axle_count": self.lidar.axle_count if self.lidar else None,
            "lidar_height_m": self.lidar.height_m if self.lidar else None,
            "lidar_speed_kmh": self.lidar.speed_kmh if self.lidar else None,
            "loop_length_m": self.loop.estimated_length_m if self.loop else None,
            "loop_occupancy_ms": self.loop.occupancy_ms if self.loop else None,
            "loop_class": self.loop.loop_class if self.loop else None,
        }


def _class_to_axles(vehicle_class: int) -> int:
    return {1: 2, 2: 2, 3: 2, 4: 2, 5: 3, 6: 4, 7: 5}.get(vehicle_class, 2)


# ─── Adapters ─────────────────────────────────────────────────────────────────

class RFIDAdapter:
    """
    RFID transponder reader adapter.
    Supports DSRC 5.9GHz and UHF EPC Gen2 protocols.
    """
    def __init__(self, config: dict):
        self.rfid_id = config["id"]
        self.protocol = config.get("protocol", "DSRC_5.9GHz")
        self.serial_port = config.get("serial_port", "/dev/ttyUSB0")
        self._connected = False

    async def connect(self):
        """Establish connection to RFID hardware."""
        # Production: open serial port or TCP connection
        self._connected = True

    async def read(self, timeout_ms: int = 200) -> Optional[RFIDRead]:
        """Read transponder if vehicle detected."""
        if not self._connected:
            return None
        # Production: poll hardware for RFID read
        # Returns None if no transponder detected
        return None

    async def disconnect(self):
        self._connected = False


class LIDARAdapter:
    """
    LIDAR point cloud adapter.
    Processes raw point cloud into axle count, height, and dimensions.
    """
    def __init__(self, config: dict):
        self.lidar_id = config["id"]
        self.endpoint = config.get("grpc_endpoint", "localhost:8080")

    async def connect(self):
        # Production: establish gRPC stream
        pass

    async def read_vehicle(self, timeout_ms: int = 300) -> Optional[LIDARRead]:
        """Classify vehicle from point cloud data."""
        # Production: receive point cloud frame, run axle detection model
        return None

    def _classify_from_dimensions(self, axles: int, height_m: float) -> int:
        """Map detected axle count and height to vehicle class."""
        if axles <= 1:
            return 1  # Motorcycle
        if axles == 2:
            return 2 if height_m < 2.0 else 4  # Car or 2-axle truck
        if axles == 3:
            return 5
        if axles <= 6:
            return 6
        return 7


class LoopAdapter:
    """
    Inductive loop detector adapter via SNMP.
    """
    def __init__(self, config: dict):
        self.loop_id = config["id"]
        self.controller_ip = config.get("controller_ip", "192.168.1.30")
        self.snmp_oid = config.get("snmp_oid", "1.3.6.1.4.1.12345.1.1")
        self._triggered = False
        self._trigger_time = 0

    async def wait_for_trigger(self, timeout_ms: int = 500) -> bool:
        """Block until loop detects vehicle or timeout."""
        # Production: SNMP poll or interrupt-driven
        return False

    async def read_signature(self) -> Optional[LoopRead]:
        """Read loop signature after vehicle passes."""
        return None


class ANPRAdapter:
    """
    Pre-processing ANPR adapter.
    Runs fast OCR as a fallback — MLFF-Vision provides higher-quality reads.
    """
    def __init__(self, camera_id: str, model_path: str = ""):
        self.camera_id = camera_id
        self.model_path = model_path

    async def read_plate(self, frame: Any) -> Optional[str]:
        """Fast ANPR read from a frame (low-confidence fallback)."""
        # Production: run ANPR model
        return None


# ─── Mock Suite (testing without hardware) ────────────────────────────────────

class MockSensorSuite:
    """
    Test doubles for all sensors.
    Generates realistic readings for specified vehicle scenarios.
    """

    SCENARIOS = {
        "clean_car": {
            "rfid": {"transponder_id": "7823-XXXX", "declared_class": 2},
            "lidar": {"axle_count": 2, "height_m": 1.45, "length_m": 4.2, "speed_kmh": 95.0},
            "loop":  {"occupancy_ms": 160, "estimated_length_m": 4.3, "loop_class": 2},
        },
        "class_mismatch_truck": {
            "rfid": {"transponder_id": "9134-YYYY", "declared_class": 2},
            "lidar": {"axle_count": 3, "height_m": 3.2, "length_m": 8.5, "speed_kmh": 72.0},
            "loop":  {"occupancy_ms": 320, "estimated_length_m": 8.8, "loop_class": 4},
        },
        "no_transponder": {
            "rfid": None,
            "lidar": {"axle_count": 2, "height_m": 1.55, "length_m": 4.6, "speed_kmh": 88.0},
            "loop":  {"occupancy_ms": 180, "estimated_length_m": 4.7, "loop_class": 2},
        },
        "convoy": {
            "rfid": {"transponder_id": "5512-ZZZZ", "declared_class": 2},
            "lidar": {"axle_count": 2, "height_m": 1.42, "length_m": 4.1, "speed_kmh": 90.0},
            "loop":  {"occupancy_ms": 440, "estimated_length_m": 11.2, "loop_class": 2},
        },
        "lift_axle_truck": {
            "rfid": {"transponder_id": "3301-AAAA", "declared_class": 5},
            "lidar": {"axle_count": 2, "height_m": 3.4, "length_m": 9.1, "speed_kmh": 65.0},
            "loop":  {"occupancy_ms": 370, "estimated_length_m": 9.4, "loop_class": 5},
        },
    }

    @classmethod
    def generate(
        cls,
        gantry_id: str,
        lane: int,
        scenario: str = "clean_car",
        add_noise: bool = True,
    ) -> SensorBundle:
        """Generate a mock SensorBundle for testing."""
        template = cls.SCENARIOS.get(scenario, cls.SCENARIOS["clean_car"])
        now_ms = int(time.time() * 1000)

        rfid = None
        if template["rfid"]:
            rfid = RFIDRead(
                transponder_id=template["rfid"]["transponder_id"],
                declared_class=template["rfid"]["declared_class"],
                account_id=f"ACC-{template['rfid']['transponder_id']}",
                read_time_ms=now_ms,
                signal_strength=0.85 + random.uniform(-0.1, 0.1) if add_noise else 0.85,
                protocol="DSRC_5.9GHz",
            )

        lidar_data = template["lidar"]
        lidar = LIDARRead(
            axle_count=lidar_data["axle_count"],
            height_m=lidar_data["height_m"] + (random.uniform(-0.05, 0.05) if add_noise else 0),
            length_m=lidar_data["length_m"],
            width_m=2.0 + random.uniform(-0.2, 0.2) if add_noise else 2.0,
            speed_kmh=lidar_data["speed_kmh"],
            derived_class=_class_to_axles(lidar_data["axle_count"]),
            confidence=0.92,
            point_count=4200,
        )

        loop_data = template["loop"]
        loop = LoopRead(
            triggered=True,
            occupancy_ms=loop_data["occupancy_ms"],
            estimated_length_m=loop_data["estimated_length_m"],
            estimated_speed_kmh=lidar_data["speed_kmh"],
            loop_class=loop_data["loop_class"],
        )

        return SensorBundle(
            gantry_id=gantry_id,
            lane=lane,
            event_time_ms=now_ms,
            rfid=rfid,
            lidar=lidar,
            loop=loop,
        )
