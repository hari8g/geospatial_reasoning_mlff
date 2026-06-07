"""
core/bev/map_builder.py

Static BEV map generation for MLFF gantries.

Implements the offline preprocessing pipeline:
  1. Parse sensor poses from config (replaces SLAM in EagleVision)
  2. Compute pairwise SE(2) distances
  3. Build viewpoint kernel K_view via heat-kernel diffusion
  4. Render BEV image for VLM spatial context
  5. Build coverage mask for spatial grounding enforcement

Mathematics implemented (Paper Section 3.2):
  d²ij = ‖ti - tj‖²/σ²t + β²θ(ri,rj)²
  Wij  = exp(-d²ij/2)              (sparse affinity graph)
  L    = I - D^{-1/2} W D^{-1/2}  (normalised Laplacian)
  K_view = exp(-τ·L)               (heat-kernel diffusion via scipy.expm)
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from scipy.linalg import expm


@dataclass
class SensorPose:
    """Position and orientation of a single sensor in BEV space."""
    sensor_id: str
    lane: int
    bev_x: float          # metres, x-axis across road
    bev_y: float          # metres, y-axis along road (neg=approach, pos=departure)
    orient_deg: float     # degrees: 0=departure, 90=left, 180=approach, 270=right
    role: str             # front_plate | rear_plate | side_axle | overhead | plate_front_zoom | ...
    coverage_radius_m: float = 5.0

    # Semantic weights per query type (loaded from config)
    plate_weight: float = 0.5
    axle_weight: float = 0.5
    class_weight: float = 0.5


@dataclass
class BEVMap:
    """
    The static spatial index for a gantry.

    Built once at installation time, reused for every transaction.
    Equivalent to EagleVision's SLAM-reconstructed scene representation,
    but trivially cheap because gantry geometry is fixed and pre-surveyed.
    """
    gantry_id: str
    total_width_m: float
    total_length_m: float
    resolution_px_per_m: float

    # Sensor database
    sensor_poses: Dict[str, SensorPose] = field(default_factory=dict)

    # Visual context for VLM
    bev_image: Optional[np.ndarray] = None        # H×W×3 rendered diagram

    # Mathematical kernels
    k_view: Optional[np.ndarray] = None           # N×N PSD viewpoint diversity kernel
    coverage_mask: Optional[np.ndarray] = None    # H×W bool coverage map

    # Sensor ordering (needed to index into K_view)
    sensor_order: List[str] = field(default_factory=list)

    @property
    def width_px(self) -> int:
        return int(self.total_width_m * self.resolution_px_per_m)

    @property
    def height_px(self) -> int:
        return int(self.total_length_m * self.resolution_px_per_m)

    def world_to_pixel(self, x_m: float, y_m: float) -> Tuple[int, int]:
        px = int((x_m / self.total_width_m) * self.width_px)
        py = int(((y_m + self.total_length_m / 2) / self.total_length_m) * self.height_px)
        return (np.clip(px, 0, self.width_px - 1),
                np.clip(py, 0, self.height_px - 1))

    def pixel_to_world(self, px: int, py: int) -> Tuple[float, float]:
        x_m = (px / self.width_px) * self.total_width_m
        y_m = (py / self.height_px) * self.total_length_m - self.total_length_m / 2
        return x_m, y_m

    def sensor_index(self, sensor_id: str) -> int:
        """Index of sensor in K_view matrix."""
        return self.sensor_order.index(sensor_id)

    def k_view_submatrix(self, sensor_ids: List[str]) -> np.ndarray:
        """Extract K_view submatrix for a subset of sensors."""
        indices = [self.sensor_index(sid) for sid in sensor_ids
                   if sid in self.sensor_order]
        return self.k_view[np.ix_(indices, indices)]


class BEVMapBuilder:
    """
    Builds the static BEV map from gantry configuration.

    This is the MLFF equivalent of EagleVision's SLAM preprocessing,
    executed once at installation rather than per-scene.
    """

    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.gantry_cfg = self.cfg["gantry"]
        self.bev_cfg = self.cfg["bev_map"]
        self.dpp_cfg = self.cfg.get("spf_dpp", {})

    def build(self) -> BEVMap:
        """Full pipeline: config → BEVMap with all fields populated."""
        print(f"[BEVMapBuilder] Building map for gantry {self.gantry_cfg['id']}...")

        bev = BEVMap(
            gantry_id=self.gantry_cfg["id"],
            total_width_m=self.bev_cfg["total_width_m"],
            total_length_m=self.bev_cfg["total_length_m"],
            resolution_px_per_m=self.bev_cfg["resolution_px_per_m"],
        )

        self._load_sensor_poses(bev)
        bev.bev_image = self._render_bev_image(bev)
        bev.coverage_mask = self._build_coverage_mask(bev)
        bev.k_view = self._compute_k_view(bev)

        # Validate PSD
        eigvals = np.linalg.eigvalsh(bev.k_view)
        if not np.all(eigvals >= -1e-6):
            raise ValueError(f"K_view is not PSD! min eigenvalue: {eigvals.min()}")

        print(f"  Sensors: {len(bev.sensor_poses)}")
        print(f"  BEV image: {bev.bev_image.shape}")
        print(f"  K_view: {bev.k_view.shape}  PSD=True  min_eig={eigvals.min():.4f}")
        print(f"  Coverage: {100*bev.coverage_mask.mean():.1f}% of BEV area covered")
        return bev

    def _load_sensor_poses(self, bev: BEVMap):
        for cam in self.cfg.get("cameras", []):
            pose = SensorPose(
                sensor_id=cam["id"],
                lane=cam["lane"],
                bev_x=cam["bev_x"],
                bev_y=cam["bev_y"],
                orient_deg=cam["orientation_deg"],
                role=cam["role"],
                coverage_radius_m=cam.get("coverage_radius_m", 5.0),
                plate_weight=cam.get("plate_weight", 0.5),
                axle_weight=cam.get("axle_weight", 0.5),
                class_weight=cam.get("class_weight", 0.5),
            )
            bev.sensor_poses[cam["id"]] = pose
            bev.sensor_order.append(cam["id"])

        for lidar in self.cfg.get("lidar", []):
            pose = SensorPose(
                sensor_id=lidar["id"],
                lane=lidar["lane"],
                bev_x=lidar["bev_x"],
                bev_y=lidar["bev_y"],
                orient_deg=270,
                role="lidar",
                coverage_radius_m=8.0,
                plate_weight=0.1,
                axle_weight=0.7,
                class_weight=0.7,
            )
            bev.sensor_poses[lidar["id"]] = pose
            bev.sensor_order.append(lidar["id"])

    def _render_bev_image(self, bev: BEVMap) -> np.ndarray:
        """Render top-down gantry diagram for VLM spatial context."""
        img = np.ones((bev.height_px, bev.width_px, 3), dtype=np.uint8) * 20

        # Lane markings
        n_lanes = self.gantry_cfg.get("lanes", 4)
        lane_w = bev.width_px / n_lanes
        for i in range(1, n_lanes):
            x = int(i * lane_w)
            cv2.line(img, (x, 0), (x, bev.height_px), (60, 60, 60), 1)

        # Gantry centre line (y=0)
        cy = bev.world_to_pixel(0, 0)[1]
        cv2.line(img, (0, cy), (bev.width_px, cy), (100, 100, 50), 2)

        role_colors = {
            "front_plate":     (0, 200, 100),
            "rear_plate":      (0, 100, 200),
            "side_axle":       (200, 100, 0),
            "overhead":        (200, 200, 0),
            "plate_front_zoom": (0, 255, 150),
            "plate_rear_zoom":  (0, 150, 255),
            "lidar":           (0, 200, 200),
        }

        for sid, pose in bev.sensor_poses.items():
            px, py = bev.world_to_pixel(pose.bev_x, pose.bev_y)
            color = role_colors.get(pose.role, (180, 180, 180))
            r_px = int(pose.coverage_radius_m * bev.resolution_px_per_m)
            cv2.circle(img, (px, py), r_px, color, 1)
            cv2.circle(img, (px, py), 5, color, -1)

            angle_rad = math.radians(pose.orient_deg)
            arrow_len = 12
            ex = int(px + arrow_len * math.sin(angle_rad))
            ey = int(py - arrow_len * math.cos(angle_rad))
            cv2.arrowedLine(img, (px, py), (ex, ey), color, 2, tipLength=0.4)

            label = pose.role.replace("_", "\n")[:8]
            cv2.putText(img, sid.split("_", 2)[-1], (px + 6, py - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, color, 1)

        return img

    def _build_coverage_mask(self, bev: BEVMap) -> np.ndarray:
        """Binary mask: True where at least one sensor has coverage."""
        mask = np.zeros((bev.height_px, bev.width_px), dtype=np.uint8)
        for pose in bev.sensor_poses.values():
            px, py = bev.world_to_pixel(pose.bev_x, pose.bev_y)
            r_px = int(pose.coverage_radius_m * bev.resolution_px_per_m)
            cv2.circle(mask, (px, py), r_px, 1, -1)
        return mask.astype(bool)

    def _compute_k_view(self, bev: BEVMap) -> np.ndarray:
        """
        Compute K_view: the viewpoint diversity kernel.

        Paper Section 3.2:
          d²ij = ‖ti-tj‖²/σ²t + β²·θ(ri,rj)²
          Wij  = exp(-d²ij/2)   if |i-j| ≤ b, else 0
          L    = I - D^{-1/2} W D^{-1/2}
          K_view = exp(-τ·L)     [scipy.linalg.expm]

        Returns N×N positive semi-definite matrix.
        """
        poses = [bev.sensor_poses[sid] for sid in bev.sensor_order]
        N = len(poses)

        sigma_t = self.dpp_cfg.get("sigma_t", 1.0)
        beta = self.dpp_cfg.get("beta", 2.0)
        bw = self.dpp_cfg.get("temporal_bandwidth", 24)
        tau = self.dpp_cfg.get("diffusion_scale", 2.0)

        # Step 1: Sparse affinity graph W
        W = np.zeros((N, N))
        for i, pi in enumerate(poses):
            for j, pj in enumerate(poses):
                if i == j or abs(i - j) > bw:
                    continue
                dt = np.array([pi.bev_x - pj.bev_x, pi.bev_y - pj.bev_y])
                dr = math.radians(pi.orient_deg - pj.orient_deg)
                dr = (dr + math.pi) % (2 * math.pi) - math.pi
                d2 = (np.dot(dt, dt) / sigma_t**2) + (beta * dr)**2
                W[i, j] = math.exp(-0.5 * d2)

        # Step 2: Normalised graph Laplacian
        degree = W.sum(axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(degree, 1e-8)))
        L = np.eye(N) - D_inv_sqrt @ W @ D_inv_sqrt

        # Step 3: Heat-kernel diffusion (matrix exponential)
        K_view = expm(-tau * L)
        return K_view

    def save(self, bev: BEVMap):
        """Persist BEV map to disk."""
        map_path = Path(self.bev_cfg["output_path"])
        pose_path = Path(self.bev_cfg["pose_db_path"])
        map_path.parent.mkdir(parents=True, exist_ok=True)
        pose_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(map_path), bev.bev_image)
        with open(pose_path, "wb") as f:
            pickle.dump(bev, f)
        print(f"  Saved: {map_path}")
        print(f"  Saved: {pose_path}")

    @staticmethod
    def load(pose_db_path: str) -> BEVMap:
        with open(pose_db_path, "rb") as f:
            return pickle.load(f)
