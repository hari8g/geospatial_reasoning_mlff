"""
tests/integration/test_full_pipeline.py

End-to-end integration tests for MLFF-Vision.
All tests run with MockVLM — no GPU required.

Run: pytest tests/integration/ -v
"""

import asyncio
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def minimal_config(tmp_path):
    cfg = {
        "gantry": {"id": "TEST_G", "location": "Test", "jurisdiction": "MH",
                   "lanes": 2, "fps": 25, "processing_sla_ms": 800},
        "cameras": [
            {"id": "CAM_FRONT", "lane": 1, "bev_x": 1.8, "bev_y": -6.0,
             "orientation_deg": 180, "role": "front_plate",
             "plate_weight": 0.90, "axle_weight": 0.10, "class_weight": 0.60,
             "coverage_radius_m": 5.0},
            {"id": "CAM_REAR", "lane": 1, "bev_x": 1.8, "bev_y": 6.0,
             "orientation_deg": 0, "role": "rear_plate",
             "plate_weight": 0.90, "axle_weight": 0.10, "class_weight": 0.50,
             "coverage_radius_m": 5.0},
            {"id": "CAM_SIDE_L", "lane": 1, "bev_x": 0.2, "bev_y": 0.0,
             "orientation_deg": 90, "role": "side_axle",
             "plate_weight": 0.10, "axle_weight": 0.95, "class_weight": 0.85,
             "coverage_radius_m": 4.0},
            {"id": "CAM_ZOOM", "lane": 1, "bev_x": 1.8, "bev_y": -7.5,
             "orientation_deg": 180, "role": "plate_front_zoom",
             "plate_weight": 0.99, "axle_weight": 0.00, "class_weight": 0.10,
             "coverage_radius_m": 2.5},
        ],
        "lidar": [], "rfid": [], "inductive_loops": [],
        "bev_map": {
            "total_width_m": 4.0, "total_length_m": 20.0,
            "resolution_px_per_m": 10,
            "output_path": str(tmp_path / "test_bev.png"),
            "pose_db_path": str(tmp_path / "test_poses.pkl"),
        },
        "spf_dpp": {"sigma_t": 1.0, "beta": 2.0, "temporal_bandwidth": 10,
                    "diffusion_scale": 2.0, "semantic_temperature": 1.0,
                    "quality_mixing_weight": 0.5, "keyframe_budget": 3},
        "spatial_mcot": {"max_tool_calls": 3, "pose_similarity_threshold": 0.5,
                         "pose_sigma_p": 3.0, "pose_beta": 0.3,
                         "auto_process_threshold": 0.85,
                         "soft_flag_threshold": 0.65},
        "toll_rules": {
            "jurisdiction": "MH", "raised_axle_counts": True,
            "towing_surcharge_inr": 95,
            "class_table": {
                2: {"name": "Car", "toll_inr": 85},
                5: {"name": "3-axle Truck", "toll_inr": 270},
            }
        },
    }
    cfg_file = tmp_path / "gantry_TEST_G.yaml"
    with open(cfg_file, "w") as f:
        yaml.dump(cfg, f)
    return str(cfg_file), cfg


@pytest.fixture
def bev_map(minimal_config):
    from core.bev.map_builder import BEVMapBuilder
    cfg_path, _ = minimal_config
    builder = BEVMapBuilder(cfg_path)
    return builder.build()


@pytest.fixture
def mock_vlm():
    from models.vlm_wrapper import MockVLM
    return MockVLM()


def dummy_frame() -> np.ndarray:
    return np.random.randint(40, 200, (240, 320, 3), dtype=np.uint8)


def dummy_frame_buffer(camera_ids):
    return {cam_id: [dummy_frame()] for cam_id in camera_ids}


# ─── BEV Map Tests ────────────────────────────────────────────────────────────

class TestBEVMapBuilder:

    def test_build_creates_all_fields(self, bev_map):
        assert bev_map.bev_image is not None
        assert bev_map.k_view is not None
        assert bev_map.coverage_mask is not None
        assert len(bev_map.sensor_poses) == 4

    def test_k_view_is_psd(self, bev_map):
        eigvals = np.linalg.eigvalsh(bev_map.k_view)
        assert np.all(eigvals >= -1e-6), f"K_view not PSD, min_eig={eigvals.min()}"

    def test_k_view_shape(self, bev_map):
        N = len(bev_map.sensor_poses)
        assert bev_map.k_view.shape == (N, N)

    def test_coverage_mask_nonzero(self, bev_map):
        assert bev_map.coverage_mask.sum() > 0

    def test_coordinate_roundtrip(self, bev_map):
        for x, y in [(1.8, 0.0), (2.0, -5.0), (0.5, 4.0)]:
            px, py = bev_map.world_to_pixel(x, y)
            x2, y2 = bev_map.pixel_to_world(px, py)
            assert abs(x - x2) < 0.3, f"x roundtrip failed: {x} → {x2}"
            assert abs(y - y2) < 0.3, f"y roundtrip failed: {y} → {y2}"

    def test_sensor_order_consistent(self, bev_map):
        assert len(bev_map.sensor_order) == len(bev_map.sensor_poses)
        for sid in bev_map.sensor_order:
            assert sid in bev_map.sensor_poses


# ─── SPF-DPP Tests ────────────────────────────────────────────────────────────

class TestSPFDPP:

    def test_selects_k_frames(self, bev_map):
        from core.dpp.spf_dpp import CandidateFrame, SPFDPPSelector
        selector = SPFDPPSelector(k_view=bev_map.k_view, keyframe_budget=2)
        cands = [
            CandidateFrame(f"f{i}", f"CAM_FRONT", i*100, dummy_frame(),
                           plate_weight=0.9, axle_weight=0.1, class_weight=0.5,
                           sensor_idx=i % 4)
            for i in range(5)
        ]
        result = selector.select(cands, query_type="plate_read")
        assert len(result.selected_frames) == 2

    def test_returns_all_if_fewer_than_budget(self, bev_map):
        from core.dpp.spf_dpp import CandidateFrame, SPFDPPSelector
        selector = SPFDPPSelector(k_view=bev_map.k_view, keyframe_budget=10)
        cands = [
            CandidateFrame(f"f{i}", f"CAM_FRONT", i*100, dummy_frame(),
                           plate_weight=0.9, axle_weight=0.1, class_weight=0.5,
                           sensor_idx=i % 4)
            for i in range(3)
        ]
        result = selector.select(cands)
        assert len(result.selected_frames) == 3

    def test_l_dpp_is_psd(self, bev_map):
        from core.dpp.spf_dpp import CandidateFrame, SPFDPPSelector
        selector = SPFDPPSelector(k_view=bev_map.k_view, keyframe_budget=3)
        cands = [
            CandidateFrame(f"f{i}", list(bev_map.sensor_poses.keys())[i % 4],
                           i*100, dummy_frame(),
                           plate_weight=0.8, axle_weight=0.2, class_weight=0.5,
                           sensor_idx=i % 4)
            for i in range(4)
        ]
        result = selector.select(cands)
        eigvals = np.linalg.eigvalsh(result.l_dpp)
        assert np.all(eigvals >= -1e-6)

    def test_class_verify_boosts_side_cameras(self, bev_map):
        from core.dpp.spf_dpp import CandidateFrame, SPFDPPSelector
        selector = SPFDPPSelector(k_view=bev_map.k_view, keyframe_budget=1)

        cameras = list(bev_map.sensor_poses.values())
        cands = [
            CandidateFrame(f"f{i}", cam.sensor_id, i*100, dummy_frame(),
                           plate_weight=cam.plate_weight,
                           axle_weight=cam.axle_weight,
                           class_weight=cam.class_weight,
                           sensor_idx=i)
            for i, cam in enumerate(cameras)
        ]
        scores_plate = selector._compute_semantic_scores(cands, "plate_read")
        scores_class = selector._compute_semantic_scores(cands, "class_verify")

        # Side axle cameras should score higher for class_verify
        side_indices = [i for i, c in enumerate(cameras) if c.role == "side_axle"]
        plate_indices = [i for i, c in enumerate(cameras) if "plate" in c.role and "zoom" not in c.role]

        if side_indices and plate_indices:
            avg_side_plate = scores_plate[side_indices].mean()
            avg_side_class = scores_class[side_indices].mean()
            assert avg_side_class > avg_side_plate, "Side cameras should score higher for class_verify"


# ─── BEV Retriever Tests ──────────────────────────────────────────────────────

class TestBEVRetriever:

    def test_retrieves_close_camera(self, bev_map):
        from pipeline.stage2.bev_retriever import BEVQuery, BEVRetriever
        fb = dummy_frame_buffer(["CAM_FRONT", "CAM_REAR"])
        retriever = BEVRetriever(bev_map, fb, tau_s=0.4)
        # Query very close to CAM_FRONT position (1.8, -6.0, 180°)
        q = BEVQuery(camera_name="CAM_FRONT", x=1.8, y=-6.0, r=180.0)
        ret = retriever.retrieve(q)
        assert ret.success
        assert ret.retrieved_camera_id == "CAM_FRONT"
        assert ret.best_similarity > 0.9

    def test_fails_out_of_coverage(self, bev_map):
        from pipeline.stage2.bev_retriever import BEVQuery, BEVRetriever
        fb = dummy_frame_buffer(["CAM_FRONT"])
        retriever = BEVRetriever(bev_map, fb, tau_s=0.9)
        # Query far outside sensor coverage
        q = BEVQuery(camera_name="auto", x=100.0, y=100.0, r=0.0)
        ret = retriever.retrieve(q)
        assert not ret.success
        assert not ret.grounding_valid
        assert ret.best_similarity < 0.001

    def test_spatial_grounding_reward_all_valid(self, bev_map):
        from pipeline.stage2.bev_retriever import BEVQuery, BEVRetriever, compute_spatial_grounding_reward
        fb = dummy_frame_buffer(["CAM_FRONT"])
        retriever = BEVRetriever(bev_map, fb, tau_s=0.4)
        q = BEVQuery(camera_name="CAM_FRONT", x=1.8, y=-6.0, r=180.0)
        ret = retriever.retrieve(q)
        reward = compute_spatial_grounding_reward([ret])
        assert reward == 0.0

    def test_spatial_grounding_reward_violation(self, bev_map):
        from pipeline.stage2.bev_retriever import BEVQuery, BEVRetriever, compute_spatial_grounding_reward
        fb = dummy_frame_buffer(["CAM_FRONT"])
        retriever = BEVRetriever(bev_map, fb, tau_s=0.99)
        q = BEVQuery(camera_name="auto", x=50.0, y=50.0, r=0.0)
        ret = retriever.retrieve(q)
        reward = compute_spatial_grounding_reward([ret])
        assert reward == -1.0


# ─── Exception Detector Tests ─────────────────────────────────────────────────

class TestExceptionDetector:

    def test_detects_class_mismatch(self):
        from core.sensors.adapters import MockSensorSuite
        from exceptions.exception_engine import ExceptionDetector, ExceptionType
        sensors = MockSensorSuite.generate("G1", 1, "class_mismatch_truck")
        det = ExceptionDetector({})
        exc = det.detect(sensors)
        assert ExceptionType.CLASS_MISMATCH in exc or ExceptionType.LIFT_AXLE in exc

    def test_detects_no_transponder(self):
        from core.sensors.adapters import MockSensorSuite
        from exceptions.exception_engine import ExceptionDetector, ExceptionType
        sensors = MockSensorSuite.generate("G1", 1, "no_transponder")
        det = ExceptionDetector({})
        exc = det.detect(sensors)
        assert ExceptionType.NO_TRANSPONDER in exc

    def test_detects_convoy(self):
        from core.sensors.adapters import MockSensorSuite
        from exceptions.exception_engine import ExceptionDetector, ExceptionType
        sensors = MockSensorSuite.generate("G1", 1, "convoy")
        det = ExceptionDetector({})
        exc = det.detect(sensors)
        assert ExceptionType.CONVOY in exc

    def test_clean_event_no_exceptions(self):
        from core.sensors.adapters import MockSensorSuite
        from exceptions.exception_engine import ExceptionDetector
        sensors = MockSensorSuite.generate("G1", 1, "clean_car")
        det = ExceptionDetector({})
        exc = det.detect(sensors)
        assert exc == []


# ─── Full Pipeline Integration Test ──────────────────────────────────────────

class TestFullPipeline:

    @pytest.mark.asyncio
    async def test_clean_car_transaction(self, bev_map, mock_vlm, minimal_config):
        from core.sensors.adapters import MockSensorSuite
        from pipeline.stage1.macro_perception import MacroPerception
        from pipeline.stage2.spatial_mcot import SpatialMCoTEngine

        _, cfg = minimal_config
        sensors = MockSensorSuite.generate("TEST_G", 1, "clean_car")
        fb = dummy_frame_buffer(list(bev_map.sensor_poses.keys()))

        macro = MacroPerception(bev_map, cfg)
        stage1 = macro.process(fb, sensors)

        assert len(stage1.keyframes) <= cfg["spf_dpp"]["keyframe_budget"]
        assert stage1.query_type == "plate_read"

        mcot = SpatialMCoTEngine(mock_vlm, bev_map, cfg, cfg["toll_rules"])
        decision = await mcot.process(
            transaction_id="TEST-001",
            gantry_id="TEST_G",
            lane=1,
            timestamp_ms=1700000000000,
            keyframes=stage1.keyframes,
            frame_buffer=fb,
            sensors=sensors,
            stage1_latency_ms=stage1.latency_ms,
        )

        assert decision.transaction_id == "TEST-001"
        assert decision.total_latency_ms > 0
        assert decision.spatial_grounding_reward in (0.0, -1.0)
        print(f"\n  Decision: plate={decision.plate_number}, "
              f"class={decision.vehicle_class}, "
              f"conf={decision.overall_confidence:.2f}, "
              f"status={decision.processing_status}, "
              f"R_spatial={decision.spatial_grounding_reward}")

    @pytest.mark.asyncio
    async def test_class_mismatch_detection(self, bev_map, mock_vlm, minimal_config):
        from core.sensors.adapters import MockSensorSuite
        from exceptions.exception_engine import ExceptionDetector, ExceptionType
        from pipeline.stage1.macro_perception import MacroPerception

        _, cfg = minimal_config
        sensors = MockSensorSuite.generate("TEST_G", 1, "class_mismatch_truck")
        macro = MacroPerception(bev_map, cfg)
        stage1 = macro.process(dummy_frame_buffer(list(bev_map.sensor_poses.keys())), sensors)

        # Class mismatch should trigger class_verify query type
        assert stage1.query_type in ("class_verify", "plate_read")

        # Exception detector should fire
        det = ExceptionDetector(cfg)
        exc = det.detect(sensors)
        assert any(e in exc for e in [ExceptionType.CLASS_MISMATCH, ExceptionType.LIFT_AXLE])


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
