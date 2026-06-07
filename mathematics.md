# MLFF-Vision Mathematics

This document provides a complete mathematical specification of the algorithms implemented in MLFF-Vision. All notation, equations, proofs, complexity bounds, and parameter mappings to code are included.

For system design context, see [architecture.md](architecture.md). For usage and configuration, see [README.md](README.md).

---

## Table of Contents

1. [Notation and Coordinate System](#1-notation-and-coordinate-system)
2. [Viewpoint Diversity Kernel K_view](#2-viewpoint-diversity-kernel-k_view)
3. [Semantics-Perspective-Fusion DPP (SPF-DPP)](#3-semantics-perspective-fusion-dpp-spf-dpp)
4. [BEV Pose Similarity and Retrieval](#4-bev-pose-similarity-and-retrieval)
5. [Spatial Grounding Reward R_spatial](#5-spatial-grounding-reward-r_spatial)
6. [Evidence Confidence and Disposition](#6-evidence-confidence-and-disposition)
7. [Toll Classification Mathematics](#7-toll-classification-mathematics)
8. [Hyperparameter Reference](#8-hyperparameter-reference)
9. [Numerical Stability](#9-numerical-stability)
10. [Implementation Mapping](#10-implementation-mapping)
11. [Worked Examples](#11-worked-examples)

---

## 1. Notation and Coordinate System

### 1.1 BEV coordinate frame

MLFF-Vision uses a fixed 2D Bird's-Eye-View (BEV) coordinate system per gantry:

| Symbol | Meaning |
|---|---|
| **Origin** | Gantry centre (overhead), `(0, 0)` |
| **x-axis** | Across the road, metres from left edge, `x ∈ [0, W]` |
| **y-axis** | Along the road; **negative** = approach side, **positive** = departure side |
| **Orientation r** | Camera heading in degrees: 0° = departure, 90° = left, 180° = approach, 270° = right |

Each sensor (camera or LIDAR) has pose **pⱼ = (xⱼ, yⱼ, rⱼ)** in this frame.

### 1.2 Sets and indices

| Symbol | Meaning |
|---|---|
| **S** | Set of all sensors at a gantry, \|S\| = N |
| **F** | Set of candidate frames in the event buffer, \|F\| = M |
| **X ⊆ {1,…,M}** | Selected subset of k frames (DPP output) |
| **k** | Keyframe budget (`keyframe_budget`) |

Each candidate frame **i** is associated with sensor index **j(i) ∈ {1,…,N}** via its camera ID.

### 1.3 Pixel mapping

World coordinates map to image pixels for coverage and rendering:

```
px = ⌊(x / W_total) · W_px⌋
py = ⌊((y + L_total/2) / L_total) · H_px⌋
```

Inverse:

```
x = (px / W_px) · W_total
y = (py / H_px) · L_total − L_total/2
```

Implementation: `BEVMap.world_to_pixel()` and `BEVMap.pixel_to_world()`.

---

## 2. Viewpoint Diversity Kernel K_view

The viewpoint kernel captures **geometric diversity** between camera poses. It is computed **offline** once per gantry and reused for every transaction.

**Implementation**: `BEVMapBuilder._compute_k_view()` in `core/bev/map_builder.py`.

### 2.1 SE(2)-inspired distance

For sensors **i** and **j** with poses **(tᵢ, rᵢ)** and **(tⱼ, rⱼ)** where **t = (x, y)**:

```
d²_ij = ‖tᵢ − tⱼ‖² / σ²_t  +  β² · θ(rᵢ, rⱼ)²
```

Where:

- **σ_t** (`sigma_t`): spatial scale in metres — normalises translation differences
- **β** (`beta`): rotation sensitivity — weights orientation difference
- **θ(rᵢ, rⱼ)**: minimal angular difference in radians:

```
θ(rᵢ, rⱼ) = wrap_to_π( rad(rᵢ) − rad(rⱼ) )
```

With wrap:

```
wrap_to_π(δ) = ((δ + π) mod 2π) − π
```

This ensures θ ∈ [−π, π].

**Code**:

```python
dt = np.array([pi.bev_x - pj.bev_x, pi.bev_y - pj.bev_y])
dr = math.radians(pi.orient_deg - pj.orient_deg)
dr = (dr + math.pi) % (2 * math.pi) - math.pi
d2 = (np.dot(dt, dt) / sigma_t**2) + (beta * dr)**2
```

### 2.2 Sparse affinity graph W

An affinity weight is assigned only to nearby sensors (bandwidth constraint):

```
W_ij = exp(−d²_ij / 2)    if |i − j| ≤ b  and  i ≠ j
W_ij = 0                   otherwise
W_ii = 0                   (no self-loops)
```

Where **b** = `temporal_bandwidth` (despite the name, it indexes sensor ordering proximity in the config list, not time).

**Rationale**: Sparsity reduces Laplacian condition number and reflects that distant sensors on a gantry may have no direct geometric adjacency in the pose graph.

### 2.3 Normalised graph Laplacian

Degree matrix:

```
D_ii = Σⱼ W_ij
```

Normalised Laplacian:

```
L = I − D^(−1/2) W D^(−1/2)
```

With safeguard: `D_ii ← max(D_ii, ε)` where ε = 1e−8 to avoid division by zero on isolated nodes.

**Properties**:

- L is symmetric positive semi-definite (PSD) when W is non-negative symmetric
- Smallest eigenvalue is 0 (constant eigenvector on connected graphs)

### 2.4 Heat-kernel diffusion

The viewpoint kernel is the **matrix heat kernel** on the pose graph:

```
K_view = exp(−τ · L)
```

Where **τ** = `diffusion_scale` (`tau` in config).

**Matrix exponential** computed via `scipy.linalg.expm(−τ · L)`.

**Interpretation**:

- Small τ: K_view ≈ I − τL (local diversity only)
- Large τ: diffusion mixes affinities across the graph (global diversity)

**Theorem (PSD preservation)**: If L is PSD and τ ≥ 0, then K_view = exp(−τL) is PSD.

*Proof sketch*: L PSD ⟹ −τL PSD for τ ≥ 0. Matrix exponential of PSD matrix is PSD (eigenvalues map as λ ↦ e^(−τλ) ≥ 0). ∎

**Runtime validation**:

```python
eigvals = np.linalg.eigvalsh(bev.k_view)
assert np.all(eigvals >= -1e-6)
```

### 2.5 Submatrix extraction

For a candidate set with sensor indices **J ⊆ {1,…,N}**:

```
K_sub = K_view[J, J]    (principal submatrix)
```

Principal submatrices of PSD matrices are PSD — required for L-ensemble construction in SPF-DPP.

---

## 3. Semantics-Perspective-Fusion DPP (SPF-DPP)

SPF-DPP selects **k** frames from M candidates that jointly maximise **semantic relevance** and **viewpoint diversity** via a Determinantal Point Process (DPP).

**Implementation**: `SPFDPPSelector` in `core/dpp/spf_dpp.py`.

### 3.1 DPP background

A DPP on a ground set **F = {1,…,M}** defines a probability over subsets:

```
P(X) ∝ det(L_X)
```

Where **L** is an M×M PSD **L-ensemble matrix** and **L_X** is the principal submatrix indexed by X.

**MAP inference** (finding argmax_X det(L_X) subject to |X| = k) is NP-hard in general. MLFF-Vision uses **greedy MAP** with a (1 − 1/e) approximation guarantee.

**Intuition**: det(L_X) is proportional to the squared volume of the parallelepiped spanned by feature vectors of items in X. Maximising det(L_X) selects items that are individually high-quality and mutually diverse.

### 3.2 Semantic scores

Each candidate frame **i** has camera-role weights from config:

- **w_plate(i)**, **w_axle(i)**, **w_class(i)** ∈ [0, 1]

Raw semantic score **sᵢ** depends on query type **q**:

| Query type q | sᵢ formula |
|---|---|
| `plate_read` | w_plate(i) |
| `class_verify` | 0.6 · w_axle(i) + 0.4 · w_class(i) |
| `axle_only` | w_axle(i) |
| `standard` | (w_plate(i) + w_axle(i) + w_class(i)) / 3 |

### 3.3 Temperature calibration

Raw scores are calibrated to [0, 1] via temperature-scaled min-max normalisation:

```
s̃ᵢ = ( exp(sᵢ / T) − min_j exp(sⱼ / T) ) / ( max_j exp(sⱼ / T) − min_j exp(sⱼ / T) )
```

Where **T** = `semantic_temperature`.

**Edge case**: If all exp scores are equal (denominator zero), set **s̃ᵢ = 0.5** for all i.

**Effect of T**:

- T → 0: winner-take-all (highest raw score → 1, others → 0)
- T → ∞: uniform s̃ᵢ (semantic signal flattened)

### 3.4 Quality vector

The quality factor encodes semantic relevance with a diversity floor:

```
qᵢ = (1 − α) + α · s̃ᵢ
```

Where **α** = `quality_mixing_weight` ∈ [0, 1].

**Properties**:

- qᵢ ∈ [1−α, 1]
- When α = 0: qᵢ = 1 for all i (pure diversity selection)
- When α = 1: qᵢ = s̃ᵢ (pure semantic selection, no floor)

**Rationale for floor (1−α)**: Even semantically weak frames can contribute geometric diversity to the selected set.

Quality matrix:

```
Q = diag(q₁, q₂, …, q_M)
```

### 3.5 L-ensemble construction

Given candidate sensor indices mapping to **K_sub** (M×M submatrix of K_view):

```
L_dpp = Q · K_sub · Q
```

Element-wise:

```
(L_dpp)_ij = qᵢ · (K_sub)_ij · qⱼ
```

**Theorem (L_dpp is PSD)**: If K_sub is PSD and Q is diagonal with qᵢ ≥ 0, then L_dpp is PSD.

*Proof*: For any vector v:

```
vᵀ L_dpp v = vᵀ Q K_sub Q v = (Qv)ᵀ K_sub (Qv) ≥ 0
```

since K_sub is PSD. ∎

### 3.6 Greedy MAP via Schur complement

**Algorithm** (select k items):

```
Input: L_dpp (M×M PSD), budget k
Output: selected set S, |S| = k

Initialize: S ← ∅, remaining ← {1,…,M}, Schur ← L_dpp

For step = 1 to k:
    i* ← argmax_{i ∈ remaining} Schur[i, i]
    S ← S ∪ {i*}
    remaining ← remaining \ {i*}
    If remaining = ∅: break
    If Schur[i*, i*] < ε: break  (numerical degeneracy)

    # Rank-1 Schur complement update on remaining indices
    pivot ← Schur[i*, i*]
    col ← Schur[remaining, i*]
    Schur[remaining, remaining] ← Schur[remaining, remaining] − (col · colᵀ) / pivot

Return S
```

**Interpretation of Schur[i,i]**: Marginal gain in log-det when adding item i to the current selected set (conditional on previous selections).

**Complexity**: O(M · k²) — each of k steps updates an (M−step) × (M−step) submatrix.

**Approximation guarantee**: Greedy maximisation of log-det under cardinality constraint achieves at least **(1 − 1/e) ≈ 63.2%** of optimal for submodular objectives (standard result for greedy DPP MAP).

### 3.7 Diagnostic: log-determinant of selected set

After selection, compute:

```
log det(L_dpp[S, S])
```

Via `np.linalg.slogdet`. Negative infinity if sign ≤ 0 (numerical issue).

**Use**: Monitor diversity quality in production dashboards (`dpp_log_det` in API response).

### 3.8 Edge case: M ≤ k

If candidate count ≤ budget, return **all** candidates without greedy selection. Semantic scores still computed for diagnostics.

---

## 4. BEV Pose Similarity and Retrieval

During Spatial MCoT, the VLM requests a view at pose **t̂ = (x̂, ŷ, r̂)**. The **BEVRetriever** finds the nearest real camera and validates coverage.

**Implementation**: `BEVRetriever._pose_similarity()` in `pipeline/stage2/bev_retriever.py`.

### 4.1 Pose similarity function

For query pose **t̂** and camera pose **tⱼ = (xⱼ, yⱼ, rⱼ)**:

```
s(t̂, tⱼ) = exp( −½ ( ‖t̂_xy − tⱼ_xy‖² / σ²_p  +  β²_p · θ(r̂, rⱼ)² ) )
```

Where:

- **σ_p** (`pose_sigma_p`): spatial scale for retrieval (metres)
- **β_p** (`pose_beta`): rotation sensitivity for retrieval
- **t̂_xy = (x̂, ŷ)**, **tⱼ_xy = (xⱼ, yⱼ)**

**Properties**:

- s ∈ (0, 1]
- s = 1 iff query exactly matches camera pose (and θ = 0)
- s → 0 as translation or rotation difference grows

**Note**: σ_p and β_p for retrieval are **independent** from σ_t and β in K_view construction — they serve different purposes (online pose matching vs offline diversity kernel).

### 4.2 Camera selection rule

Given available cameras **A ⊆ S** with frames in the buffer:

```
sⱼ = s(t̂, tⱼ)    for all j ∈ A

If VLM named camera c and c ∈ A:
    j* ← c                    (respect explicit request)
Else:
    j* ← argmax_{j ∈ A} sⱼ    (nearest pose)
```

### 4.3 Coverage threshold τ_s

Retrieval succeeds iff:

```
s_max = max_{j ∈ A} sⱼ  ≥  τ_s
```

Where **τ_s** = `pose_similarity_threshold` (default 0.75).

**Failure behaviour**: Return error message with top-3 similarities. **No frame is returned.** This prevents hallucinated evidence.

### 4.4 Retrieved frame

On success, return the **most recent frame** from camera j*:

```
frame ← frame_buffer[j*][−1]
```

Temporal selection within a camera is not optimised in v1.0 — single-frame buffer assumed per transaction.

### 4.5 Coverage mask (auxiliary)

Binary mask **C: pixel → {0, 1}**:

```
C(p) = 1   if ∃ sensor j: ‖pixel_to_world(p) − tⱼ_xy‖ ≤ Rⱼ
C(p) = 0   otherwise
```

Where **Rⱼ** = `coverage_radius_m` for sensor j.

`BEVRetriever.is_in_coverage(x, y)` checks C at the query world coordinate. Primary enforcement uses similarity threshold τ_s; coverage mask is auxiliary.

---

## 5. Spatial Grounding Reward R_spatial

The spatial grounding reward penalises transactions where the VLM requested poses that no real camera could satisfy.

**Implementation**: `compute_spatial_grounding_reward()` in `pipeline/stage2/bev_retriever.py`.

### 5.1 Definition

Let **C(τ)** = sequence of BEV retrieval attempts during transaction τ. For each attempt t:

```
s_max(t) = max_j s(t̂, tⱼ)    over available cameras
```

Grounding valid for attempt t:

```
valid(t) = 𝟙[s_max(t) ≥ τ_s]
```

Spatial grounding reward:

```
R_spatial(τ) = {  0     if valid(t) = 1  for all t ∈ C(τ)
              { −1     if ∃ t ∈ C(τ) : valid(t) = 0
```

**Implementation**:

```python
for r in retrieval_results:
    if not r.grounding_valid:
        return -1.0
return 0.0
```

### 5.2 Interpretation

| R_spatial | Meaning |
|---|---|
| 0.0 | All BEV queries were spatially grounded |
| −1.0 | At least one query failed τ_s — model requested impossible view |

**Operational target**: R_spatial violation rate < 2% of transactions.

**Note**: R_spatial is a **diagnostic signal**, not directly added to the toll amount. It feeds monitoring and dashboard alerts. Disposition is driven by evidence confidence and unsupported claims.

---

## 6. Evidence Confidence and Disposition

### 6.1 Evidence manifest

Each claim field **f** (plate, axles, class) has:

- Value **v_f**
- Source camera **c_f**
- Confidence **conf_f** ∈ [0, 1]

**Unsupported claim**: v_f is set but c_f is null.

### 6.2 Overall confidence

```
conf_overall = min { conf_f : f ∈ {plate, axle, class}, v_f is not null }
```

Conservative min-pooling: the weakest supported claim bounds the transaction confidence.

**Code**: `EvidenceManifest.overall_confidence()`.

### 6.3 Disposition thresholds

Given thresholds **τ_auto** and **τ_soft** from config:

```
                    ┌─ unsupported claims? ──yes──► REVIEW_REQUIRED
                    │
                    ├─ discrepancies non-empty?
                    │       ├─ conf < τ_soft ──yes──► REVIEW_REQUIRED
                    │       └─ else ────────────────► SOFT_FLAG
                    │
                    ├─ conf ≥ τ_auto ───────────────► AUTO_PROCESSED
                    ├─ conf ≥ τ_soft ───────────────► SOFT_FLAG
                    └─ else ────────────────────────► REVIEW_REQUIRED
```

Default: τ_auto = 0.88, τ_soft = 0.72.

---

## 7. Toll Classification Mathematics

### 7.1 Axle-to-class mapping

Visual axle count **a** maps to toll class:

| Axles a | Visual class |
|---|---|
| 1 | 1 (Motorcycle) |
| 2 | 2 (Car/Van) |
| 3 | 5 (3-axle truck) |
| 4, 5 | 6 (4–6 axle) |
| 6+ | 7 (Multi-axle) |

```
visual_class = axle_to_class(a) = {1→1, 2→2, 3→5, 4→6, 5→6, 6→7}[a]
```

### 7.2 Conservative fusion

Given RFID declared class **c_RFID** and visual class **c_vis**:

```
c_final = max(c_RFID, c_vis)
```

Billing uses the **higher** (typically more expensive) class.

### 7.3 Toll amount

```
toll = class_table[c_final].toll_inr
```

With optional surcharges:

```
toll_total = toll + towing_surcharge · 𝟙[trailer_detected]
```

Default towing surcharge: ₹95 (`towing_surcharge_inr`).

### 7.4 Lift axle jurisdiction rule

If lift axle detected and `raised_axle_counts = true`:

```
c_final ← max(c_final, visual_class_from_all_axles_including_raised)
```

Jurisdiction-specific; configured in `toll_rules.raised_axle_counts`.

### 7.5 Expected axles from RFID class

For exception detection:

```
expected_axles(c) = {1→2, 2→2, 3→2, 4→2, 5→3, 6→4, 7→5}[c]
```

Class mismatch if:

```
|a_LIDAR − expected_axles(c_RFID)| ≥ 1
```

---

## 8. Hyperparameter Reference

### 8.1 BEV / K_view parameters

| Parameter | YAML key | Default | Role |
|---|---|---|---|
| σ_t | `spf_dpp.sigma_t` | 1.0 | Translation scale in d²_ij (metres) |
| β | `spf_dpp.beta` | 2.0 | Rotation weight in d²_ij |
| b | `spf_dpp.temporal_bandwidth` | 24 | Sensor index bandwidth for W |
| τ | `spf_dpp.diffusion_scale` | 2.0 | Heat-kernel diffusion time |

### 8.2 SPF-DPP parameters

| Parameter | YAML key | Default | Role |
|---|---|---|---|
| k | `spf_dpp.keyframe_budget` | 10 | Number of keyframes selected |
| α | `spf_dpp.quality_mixing_weight` | 0.5 | Semantic vs diversity tradeoff |
| T | `spf_dpp.semantic_temperature` | 1.0 | Softmax calibration temperature |

### 8.3 BEV retrieval parameters

| Parameter | YAML key | Default | Role |
|---|---|---|---|
| τ_s | `spatial_mcot.pose_similarity_threshold` | 0.75 | Minimum similarity for valid retrieval |
| σ_p | `spatial_mcot.pose_sigma_p` | 2.0 | Translation scale in pose similarity (m) |
| β_p | `spatial_mcot.pose_beta` | 0.3 | Rotation weight in pose similarity |

### 8.4 Disposition parameters

| Parameter | YAML key | Default | Role |
|---|---|---|---|
| τ_auto | `spatial_mcot.auto_process_threshold` | 0.88 | Auto-process confidence floor |
| τ_soft | `spatial_mcot.soft_flag_threshold` | 0.72 | Soft-flag confidence floor |
| max queries | `spatial_mcot.max_tool_calls` | 6 | Max BEV retrievals per transaction |

---

## 9. Numerical Stability

### 9.1 PSD checks

| Matrix | Check | Tolerance |
|---|---|---|
| K_view | min eigenvalue ≥ 0 | 1e−6 |
| L_dpp | min eigenvalue ≥ 0 | 1e−6 |

### 9.2 Schur complement degeneracy

If pivot **Schur[i*, i*] < 1e−10**, greedy MAP terminates early. Remaining slots may be unfilled — acceptable when candidate pool is numerically rank-deficient.

### 9.3 Degree matrix safeguard

```
D_ii ← max(Σⱼ W_ij, 1e−8)
```

Prevents NaN in D^(−1/2) for isolated sensors.

### 9.4 Similarity underflow

Pose similarity uses `exp(−½ · ...)`. Large distances → similarity ≈ 0 without underflow issues (double precision).

### 9.5 slogdet for log-det

Use `np.linalg.slogdet` rather than `log(det(·))` directly to handle large matrices and avoid log(0).

---

## 10. Implementation Mapping

| Mathematical object | Code location |
|---|---|
| d²_ij, W, L, K_view | `BEVMapBuilder._compute_k_view()` |
| s̃ᵢ, qᵢ, L_dpp | `SPFDPPSelector._compute_semantic_scores()`, `_compute_quality()`, `_build_l_ensemble()` |
| Greedy MAP | `SPFDPPSelector._greedy_map()` |
| s(t̂, tⱼ), τ_s check | `BEVRetriever._pose_similarity()`, `.retrieve()` |
| R_spatial | `compute_spatial_grounding_reward()` |
| conf_overall | `EvidenceManifest.overall_confidence()` |
| c_final, toll | `SpatialMCoTEngine._apply_toll_rules()` |
| Query type → sᵢ | `SPFDPPSelector._compute_semantic_scores()` |
| infer query type | `infer_query_type()` in `macro_perception.py` |

---

## 11. Worked Examples

### 11.1 K_view for two adjacent cameras

**Setup**: Two cameras at (1.8, −6.0, 180°) and (1.8, 6.0, 0°). σ_t = 1.0, β = 2.0, b ≥ 1.

**Step 1 — distance**:

```
Δt = (0, 12),  ‖Δt‖² = 144
θ = wrap(π − 0) = π
d² = 144/1 + (2·π)² ≈ 144 + 39.5 = 183.5
```

**Step 2 — affinity**:

```
W_12 = exp(−183.5/2) ≈ exp(−91.75) ≈ 0
```

Cameras 12 m apart with opposing orientations have **negligible affinity** — K_view treats them as highly diverse (desirable for DPP).

### 11.2 Pose similarity for exact match

Query (1.8, −6.0, 180°), camera at (1.8, −6.0, 180°), σ_p = 2.0, β_p = 0.3:

```
pos_sq = 0, rot_sq = 0
s = exp(0) = 1.0  ≥  τ_s = 0.75  ✓ SUCCESS
```

### 11.3 Pose similarity for far query

Query (100, 100, 0°), nearest camera at (1.8, −6.0, 180°), σ_p = 2.0:

```
pos_sq = ((100−1.8)² + (100+6)²) / 4 ≈ (9648 + 11236) / 4 ≈ 5221
s = exp(−2610.5) ≈ 0  <  τ_s  ✗ FAILURE, R_spatial = −1
```

### 11.4 SPF-DPP quality with α = 0.5

Suppose s̃ = [1.0, 0.0] for two candidates:

```
q = (1 − 0.5) + 0.5 · s̃ = [0.5 + 0.5, 0.5 + 0] = [1.0, 0.5]
```

Even the low-semantic candidate retains q = 0.5 (50% quality floor), allowing it to be selected for diversity if K_sub cross-term is large.

### 11.5 Greedy MAP intuition (k = 2, M = 3)

Suppose L_dpp diagonal = [0.9, 0.8, 0.3] initially:

1. Select item 1 (diag 0.9)
2. Schur complement reduces effective diagonals for items 2, 3
3. Select item with highest **conditional** marginal gain

If items 1 and 2 are highly correlated in L_dpp, item 2's Schur diagonal drops after selecting 1 — item 3 (diverse) may win step 2 despite lower initial diagonal.

This is the core DPP diversity mechanism.

### 11.6 Toll example: class mismatch

- RFID declared class: 2 (Car)
- Visual axles: 3 → visual class 5 (3-axle truck)
- c_final = max(2, 5) = 5
- toll = class_table[5].toll_inr = ₹270 (MH jurisdiction default)

---

## Appendix A: Relationship to EagleVision

| EagleVision concept | MLFF-Vision adaptation |
|---|---|
| SLAM scene reconstruction | Static YAML survey → BEVMapBuilder |
| Viewpoint diversity kernel | Same heat-kernel formulation on sensor graph |
| DPP frame selection | SPF-DPP with query-type semantic fusion |
| Spatial MCoT | Same iterative BEV query loop |
| Spatial grounding | Same R_spatial definition; enforced in BEVRetriever |
| Dynamic scenes | Fixed gantry geometry; no per-scene mapping |

---

## Appendix B: Complexity Summary

| Operation | Complexity | When executed |
|---|---|---|
| K_view construction | O(N³) for expm | Offline, once per gantry |
| SPF-DPP greedy MAP | O(M · k²) | Per transaction, Stage 1 |
| Pose similarity (all cameras) | O(\|A\|) | Per BEV query, Stage 2 |
| VLM generation | O(model) | Dominates Stage 2 latency |
| Coverage mask lookup | O(1) | Per is_in_coverage check |

Typical values: N ≈ 20–30 sensors, M ≈ 50–200 frames, k ≈ 10, BEV queries ≤ 6.

---

## Appendix C: Symbols Quick Reference

| Symbol | Definition |
|---|---|
| K_view | N×N viewpoint diversity kernel (PSD) |
| L_dpp | M×M L-ensemble matrix for DPP |
| Q | diag(q₁,…,q_M) quality matrix |
| s̃ᵢ | Temperature-calibrated semantic score |
| qᵢ | Quality factor (1−α) + α·s̃ᵢ |
| τ_s | Pose similarity coverage threshold |
| R_spatial | Spatial grounding reward ∈ {0, −1} |
| σ_t, β | K_view distance parameters |
| σ_p, β_p | Retrieval similarity parameters |
| α | Quality mixing weight |
| T | Semantic temperature |
