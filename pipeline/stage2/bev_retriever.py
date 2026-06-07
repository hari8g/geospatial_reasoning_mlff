"""
pipeline/stage2/bev_retriever.py

BEV-Grounded Pose Retrieval (Paper Section 3.3).

Implements the frame retrieval mechanism for Spatial MCoT:
  s_tj = exp(-½(‖(x̂,ŷ)-(xⱼ,yⱼ)‖²/σ²_p + β²(r̂-rⱼ)²))

And the spatial grounding reward:
  R_spatial = -1  if ∃ t s.t. s_max(t) < τ_s
             =  0  otherwise
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.bev.map_builder import BEVMap, SensorPose


@dataclass
class BEVQuery:
    """A pose query on the BEV plane from the VLM."""
    camera_name: str        # Camera the model wants (may be absent)
    x: float               # BEV x coordinate (metres)
    y: float               # BEV y coordinate (metres)
    r: float               # Orientation (degrees)
    reason: str = ""       # VLM's stated reason for this query


@dataclass
class RetrievalResult:
    """Result of a single BEV pose retrieval attempt."""
    query: BEVQuery
    retrieved_camera_id: Optional[str]
    retrieved_frame: Optional[np.ndarray]
    best_similarity: float
    all_similarities: Dict[str, float]
    success: bool                     # best_similarity >= tau_s
    grounding_valid: bool             # same as success (for R_spatial)
    error_message: Optional[str] = None


class BEVRetriever:
    """
    Retrieves the nearest real camera frame to a requested BEV pose.

    The spatial grounding check (tau_s) is enforced here in code —
    not as a prompt instruction. Out-of-coverage queries return
    an error, not a hallucinated frame.
    """

    def __init__(
        self,
        bev_map: BEVMap,
        frame_buffer: Dict[str, List[np.ndarray]],
        tau_s: float = 0.75,        # Coverage threshold
        sigma_p: float = 2.0,       # Spatial scale (metres)
        beta: float = 0.3,          # Rotation sensitivity
    ):
        self.bev_map = bev_map
        self.frame_buffer = frame_buffer
        self.tau_s = tau_s
        self.sigma_p = sigma_p
        self.beta = beta

    def retrieve(self, query: BEVQuery) -> RetrievalResult:
        """
        Find the real camera frame closest to the queried BEV pose.

        If the VLM named a specific camera and it's available, prioritise it.
        Otherwise compute similarity to all cameras.

        Paper eq:
          s_tj = exp(-½(‖(x̂,ŷ)-(xⱼ,yⱼ)‖²/σ²_p + β²(r̂-rⱼ)²))
        """
        available = {sid: pose for sid, pose in self.bev_map.sensor_poses.items()
                     if sid in self.frame_buffer and self.frame_buffer[sid]}

        if not available:
            return RetrievalResult(
                query=query, retrieved_camera_id=None, retrieved_frame=None,
                best_similarity=0.0, all_similarities={}, success=False,
                grounding_valid=False, error_message="No cameras available",
            )

        # Compute similarity to all available cameras
        sims = {
            sid: self._pose_similarity(query.x, query.y, query.r, pose)
            for sid, pose in available.items()
        }

        # Prefer named camera if requested and available
        if query.camera_name and query.camera_name in sims:
            best_id = query.camera_name
            best_sim = sims[best_id]
        else:
            best_id = max(sims, key=sims.get)
            best_sim = sims[best_id]

        success = best_sim >= self.tau_s

        if success:
            # Retrieve most recent frame from best camera
            frames = self.frame_buffer[best_id]
            retrieved_frame = frames[-1]
            return RetrievalResult(
                query=query,
                retrieved_camera_id=best_id,
                retrieved_frame=retrieved_frame,
                best_similarity=best_sim,
                all_similarities=sims,
                success=True,
                grounding_valid=True,
            )
        else:
            # Spatial grounding failure
            top_3 = sorted(sims.items(), key=lambda x: -x[1])[:3]
            top_str = ", ".join(f"{k}:{v:.3f}" for k, v in top_3)
            return RetrievalResult(
                query=query,
                retrieved_camera_id=None,
                retrieved_frame=None,
                best_similarity=best_sim,
                all_similarities=sims,
                success=False,
                grounding_valid=False,
                error_message=(
                    f"No camera covers pose ({query.x:.1f}, {query.y:.1f}, {query.r:.0f}°). "
                    f"Best similarity: {best_sim:.4f} < τₛ={self.tau_s}. "
                    f"Closest cameras: {top_str}"
                ),
            )

    def _pose_similarity(
        self, qx: float, qy: float, qr: float, cam: SensorPose
    ) -> float:
        """
        Spatial similarity between query pose and camera.

        s_tj = exp(-½(‖Δpos‖²/σ²_p + β²·Δr²))
        """
        dx = qx - cam.bev_x
        dy = qy - cam.bev_y
        pos_sq = (dx**2 + dy**2) / (self.sigma_p**2)

        dr = math.radians(qr - cam.orient_deg)
        dr = (dr + math.pi) % (2 * math.pi) - math.pi
        rot_sq = (self.beta * dr)**2

        return math.exp(-0.5 * (pos_sq + rot_sq))

    def is_in_coverage(self, x: float, y: float) -> bool:
        """Check if a BEV coordinate is within sensor coverage."""
        px, py = self.bev_map.world_to_pixel(x, y)
        h, w = self.bev_map.coverage_mask.shape
        if 0 <= py < h and 0 <= px < w:
            return bool(self.bev_map.coverage_mask[py, px])
        return False


def compute_spatial_grounding_reward(
    retrieval_results: List[RetrievalResult],
) -> float:
    """
    R_spatial from Paper Section 3.3:

      R_spatial(τ) = -1  if ∃ t ∈ C(τ) s.t. s_max(t) < τ_s
                  =   0  otherwise

    Returns: 0.0 (all grounded) or -1.0 (at least one violation)
    """
    for r in retrieval_results:
        if not r.grounding_valid:
            return -1.0
    return 0.0
