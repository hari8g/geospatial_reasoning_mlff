"""
core/dpp/spf_dpp.py

Semantics-Perspective-Fusion Determinantal Point Process for MLFF.

Implements Paper Section 3.2 in full:
  1. Semantic score computation with temperature calibration
  2. Quality matrix Q = diag((1-α) + α·s̃ᵢ) with semantic floor
  3. L-ensemble: L_dpp = Q·K_view·Q  (PSD proven)
  4. Greedy MAP via Schur complement rank-1 updates: O(Nk²)
     Approximation guarantee: (1 - 1/e) ≈ 63%
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CandidateFrame:
    """A single frame from the transaction event buffer."""
    frame_id: str
    camera_id: str
    timestamp_ms: int
    image: np.ndarray           # H×W×3

    # Pre-computed semantic scores (from camera role config)
    plate_weight: float = 0.5
    axle_weight: float = 0.5
    class_weight: float = 0.5

    # Set after SPF-DPP scoring
    semantic_score: float = 0.0
    quality_value: float = 0.0

    # Index into BEV sensor_order (for K_view lookup)
    sensor_idx: int = 0


@dataclass
class DPPResult:
    """Output of one SPF-DPP selection run."""
    selected_frames: List[CandidateFrame]
    semantic_scores: np.ndarray    # N-length, all candidates
    quality_values: np.ndarray     # N-length, (1-α) + α·s̃ᵢ
    l_dpp: np.ndarray              # N×N L-ensemble matrix
    log_det_selected: float        # log det(L_dpp,X) of selected subset
    query_type: str
    latency_ms: float


class SPFDPPSelector:
    """
    Semantics-Perspective-Fusion DPP frame selector.

    Given N candidate frames and the pre-computed K_view kernel,
    selects k frames that jointly maximise semantic relevance AND
    viewpoint diversity (via log-determinant maximisation).
    """

    def __init__(
        self,
        k_view: np.ndarray,           # N_sensors × N_sensors PSD kernel from BEVMap
        keyframe_budget: int = 10,
        quality_mixing_weight: float = 0.5,    # α: semantic vs diversity tradeoff
        semantic_temperature: float = 1.0,     # T: softmax calibration temperature
    ):
        self.k_view = k_view
        self.k = keyframe_budget
        self.alpha = quality_mixing_weight
        self.temperature = semantic_temperature

    # ── Public API ────────────────────────────────────────────────────────────

    def select(
        self,
        candidates: List[CandidateFrame],
        query_type: str = "standard",
    ) -> DPPResult:
        """
        Select k frames from candidates using SPF-DPP.

        Args:
            candidates: All frames from the event buffer
            query_type: "plate_read" | "class_verify" | "standard"

        Returns:
            DPPResult with selected frames and diagnostic data
        """
        t_start = time.monotonic()

        if len(candidates) <= self.k:
            # Fewer candidates than budget: return all
            scores = self._compute_semantic_scores(candidates, query_type)
            q = self._compute_quality(scores)
            for i, f in enumerate(candidates):
                f.semantic_score = float(scores[i])
                f.quality_value = float(q[i])
            dummy_L = np.eye(len(candidates))
            return DPPResult(
                selected_frames=sorted(candidates, key=lambda f: f.timestamp_ms),
                semantic_scores=scores, quality_values=q,
                l_dpp=dummy_L, log_det_selected=0.0,
                query_type=query_type,
                latency_ms=(time.monotonic() - t_start) * 1000,
            )

        # Step 1: Semantic scores with temperature calibration
        scores = self._compute_semantic_scores(candidates, query_type)

        # Step 2: Quality matrix Q
        q = self._compute_quality(scores)

        # Step 3: K_view submatrix for these sensors
        indices = [f.sensor_idx for f in candidates]
        K_sub = self.k_view[np.ix_(indices, indices)]

        # Step 4: L-ensemble L_dpp = Q·K_view·Q
        L_dpp = self._build_l_ensemble(K_sub, q)

        # Step 5: Greedy MAP selection (Schur complement)
        selected_indices = self._greedy_map(L_dpp, self.k)
        selected = [candidates[i] for i in selected_indices]

        # Annotate scores back onto frames
        for i, f in enumerate(candidates):
            f.semantic_score = float(scores[i])
            f.quality_value = float(q[i])

        # Diagnostic: log-det of selected submatrix
        L_sel = L_dpp[np.ix_(selected_indices, selected_indices)]
        sign, logdet = np.linalg.slogdet(L_sel)
        log_det_val = float(logdet) if sign > 0 else float('-inf')

        return DPPResult(
            selected_frames=sorted(selected, key=lambda f: f.timestamp_ms),
            semantic_scores=scores, quality_values=q,
            l_dpp=L_dpp, log_det_selected=log_det_val,
            query_type=query_type,
            latency_ms=(time.monotonic() - t_start) * 1000,
        )

    # ── Core Mathematics ──────────────────────────────────────────────────────

    def _compute_semantic_scores(
        self,
        candidates: List[CandidateFrame],
        query_type: str,
    ) -> np.ndarray:
        """
        Compute s̃ᵢ for each candidate frame.

        Raw scores from camera role weights, calibrated by temperature softmax:
          s̃ᵢ = norm₀₋₁(exp(sᵢ / T))
        """
        weight_fns = {
            "plate_read":   lambda f: f.plate_weight,
            "class_verify": lambda f: f.axle_weight * 0.6 + f.class_weight * 0.4,
            "axle_only":    lambda f: f.axle_weight,
            "standard":     lambda f: (f.plate_weight + f.axle_weight + f.class_weight) / 3,
        }
        weight_fn = weight_fns.get(query_type, weight_fns["standard"])
        raw = np.array([weight_fn(f) for f in candidates], dtype=np.float64)

        # Temperature-scaled softmax calibration
        exp_scores = np.exp(raw / self.temperature)
        s_min, s_max = exp_scores.min(), exp_scores.max()
        if s_max > s_min:
            return (exp_scores - s_min) / (s_max - s_min)
        return np.ones(len(candidates)) * 0.5

    def _compute_quality(self, semantic_scores: np.ndarray) -> np.ndarray:
        """
        Quality vector: qᵢ = (1-α) + α·s̃ᵢ

        The floor (1-α) ensures even low-relevance frames
        can be selected for their geometric diversity contribution.
        """
        return (1 - self.alpha) + self.alpha * semantic_scores

    def _build_l_ensemble(
        self,
        K_sub: np.ndarray,
        quality: np.ndarray,
    ) -> np.ndarray:
        """
        L_dpp = Q · K_view · Q

        PSD proof: K_view is PSD (heat diffusion preserves PSD).
        Q is diagonal nonneg. For any v: v^T(QKQ)v = (Qv)^T K (Qv) ≥ 0. QED.
        """
        Q = np.diag(quality)
        return Q @ K_sub @ Q

    def _greedy_map(self, L_dpp: np.ndarray, k: int) -> List[int]:
        """
        Greedy MAP inference via Schur complement rank-1 updates.

        Algorithm:
          schur ← L_dpp
          for step in 1..k:
            i* = argmax_i schur[i,i]   (highest marginal log-det gain)
            selected.append(i*)
            schur[remaining,remaining] -= outer(col,col) / pivot

        Complexity: O(N·k²)
        Guarantee:  (1 - 1/e) ≈ 63.2% of optimal
        """
        N = L_dpp.shape[0]
        k = min(k, N)
        schur = L_dpp.astype(np.float64).copy()
        selected = []
        remaining = list(range(N))

        for _ in range(k):
            if not remaining:
                break

            # Select item with maximum diagonal (marginal gain in log-det)
            best = max(remaining, key=lambda i: schur[i, i])
            selected.append(best)
            remaining.remove(best)

            if not remaining:
                break

            # Rank-1 Schur complement update
            pivot = schur[best, best]
            if pivot < 1e-10:
                break   # Numerical degeneracy

            rem = np.array(remaining)
            col = schur[rem, best]
            schur[np.ix_(rem, rem)] -= np.outer(col, col) / pivot

        return selected
