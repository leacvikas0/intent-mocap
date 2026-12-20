# intent-mocap

**Video → Synchronized 3D Performance & Intent Capture Bundle**

Captures more than raw body skeletons: produces synchronized body motion (`SMPL-H`), native 3D hands (`MANO`), **adaptive per-frame regime-routed head pose & 3D eye gaze**, **51/52 ARKit facial expressions**, **head-vs-torso facing dissociation**, and **scale-invariant semantic intent beats** (`camera_glance`, `smile`, `smirk`, `brow_raise`, `blink`, `wave`, `hand_on_face`, `hands_under_chin`) — with reusable, account-agnostic Modal GPU scripts and a `$0` local CPU face/gaze/expression extractor.

**Companion retargeter:** [intent-retarget](https://github.com/leacvikas0/intent-retarget) &middot; **Project showcase:** https://leacvikas0.github.io/motion-intent/

> Designed to stay **100% free of personal paths, tokens, emails, or hardcoded cloud profiles**. Enforced automatically by `scripts/audit_pii.py` in unit tests and CI.

---

## Adaptive Head & Gaze Routing (Best Tool for the Exact Moment)

Single frontal trackers collapse past ~45°–60° yaw or during cheek touches and back-turns. `intent-mocap` routes experts per frame and blends them smoothly on `SO(3)`:

| Regime | Head Pose Expert | Gaze Expert | Expressions |
|---|---|---|---|
| **Frontal** (`\|yaw\| < 30°`) | MediaPipe FaceLandmarker (`$0` CPU) + 6DRepNet check | UniGaze / L2CS-Net (decoupled from head yaw) | MediaPipe 51 ARKit blendshapes |
| **Oblique / Profile** (`30°–95°`) | **6DRepNet** (continuous 6D rotation; optional `6DRepNet360` Panoptic weights) | **Gaze-LLE** (CVPR 2025 DINOv2 scene target) + UniGaze | Smooth decay until confidence recovers |
| **Rear / Occluded** (`> 95°`) | **SAM-3D-Body** MHR cranial triad + 6DRepNet | **Gaze-LLE** head-prompted scene attention | Released smoothly to neutral |

---

## Quick Start

```bash
python -m pip install -e ".[face]"

# 1. Generate & validate a synthetic capture bundle (CPU, <1s)
python -m intent_mocap demo-synthetic --output-dir runs/demo_bundle

# 2. Extract 3D head pose + 51 ARKit blendshapes + iris gaze on real video ($0 CPU)
python -m intent_mocap capture-head \
  --video path/to/clip.mp4 \
  --output runs/clip/head_pose.npz \
  --expressions-out runs/clip/face_expressions.npz \
  --debug-sheet runs/clip/head_debug.png \
  --overwrite

# 3. Extract semantic intent beats (camera glances, turns, smiles, waves, cheek touches, under-chin)
python -m intent_mocap extract-intent \
  --head-pose runs/clip/head_pose.npz \
  --face-expressions runs/clip/face_expressions.npz \
  --wilor-hands runs/clip/wilor_hands.npz \
  --output runs/clip/intent_beats.json

# 4. Validate synchronized bundle schema v1.0
python -m intent_mocap validate runs/clip
```

---

## Reusable Modal GPU Runners (Account-Agnostic)

Never hardcode profiles, volumes, or secrets. Configure via environment variables or CLI flags:

```bash
# Dry-run ($0 local verification)
python intent_mocap/wilor_modal.py --video clip.mp4 --output wilor.npz --dry-run
python intent_mocap/head_gaze_experts_modal.py --video clip.mp4 --output-dir out/ --dry-run

# Live GPU (bring any Modal account + volume)
MODAL_PROFILE=my-profile REACH_FLOWHMR_VOLUME=my-vol \
  modal run intent_mocap/wilor_modal.py --video clip.mp4 --bbox-npz bbox.npz --output wilor.npz

MODAL_PROFILE=my-profile MOCAP_MODEL_VOLUME=my-vol \
  modal run intent_mocap/head_gaze_experts_modal.py --video clip.mp4 --bbox-npz bbox.npz --output-dir out/

# Parallel multi-clip FlowHMR batch with continuous solo-actor bbox tracker
MODAL_PROFILE=my-profile MOCAP_FLOWHMR_VOL=my-vol \
  python cloud/modal_batch_flowhmr.py --videos c1.mp4 c2.mp4 --output-dir runs/batch
```

---

## Key Modules

- `intent_mocap/solo_bbox.py` — Continuous bidirectional solo-actor bounding-box tracker (survives rapid spins & occlusions without ID switches or dropped frames).
- `intent_mocap/head_capture.py` — Cropped-ROI MediaPipe `FaceLandmarker` (3D head pose + 51 ARKit blendshapes + iris gaze + `min_det_conf=0.55` back-turn guard + SAM-3D-Body profile fallback).
- `intent_mocap/expression_intent.py` — Resting-bias calibration, blink-preserving smoothing, eye-compensated camera-glance detection, and scale-invariant semantic beat detection.
- `intent_mocap/adaptive_head_gaze.py` — Per-frame regime-routed geodesic `SO(3)` Karcher mean fusion & decoupled 3D gaze routing.
- `intent_mocap/head_gaze_experts_modal.py` — Modal GPU runner for **6DRepNet** (default HF mirror `osanseviero/6DRepNet_300W_LP_AFLW2000`; supports custom `6DRepNet360` weights) & **Gaze-LLE** (DINOv2).
- `intent_mocap/wilor_modal.py` — Modal GPU runner for **WiLoR** (CVPR 2025 FP16 MANO 3D hands with runtime Chumpy sanitizer & SHA-256 verification).
- `intent_mocap/flowhmr_modal.py` & `cloud/modal_batch_flowhmr.py` — Parameterized FlowHMR GPU runners.
- `intent_mocap/schema.py` — Bundle v1.0 schema validator.
- `scripts/audit_pii.py` — Automated PII/token/path hygiene gate.

## Tests & Hygiene

```bash
python scripts/audit_pii.py
python -m unittest discover -s tests -v
```

Pairs directly with **[intent-retarget](../intent-retarget)**. MIT License. See third-party model licenses before commercial use.
