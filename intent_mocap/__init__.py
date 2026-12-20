"""intent-mocap: Synchronized 3D body, hand, head, iris-gaze & ARKit facial-expression capture."""
from __future__ import annotations

from intent_mocap.expression_intent import (
    ARKIT_BLENDSHAPES,
    classify_facing_and_camera_intent,
    compute_eye_gaze_from_blendshapes,
    detect_intent_beats,
    smooth_and_calibrate_blendshapes,
)
from intent_mocap.schema import BUNDLE_SCHEMA_VERSION, validate_bundle
from intent_mocap.solo_bbox import save_solo_bbox_npz, track_solo_actor_bboxes

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ARKIT_BLENDSHAPES",
    "BUNDLE_SCHEMA_VERSION",
    "classify_facing_and_camera_intent",
    "compute_eye_gaze_from_blendshapes",
    "detect_intent_beats",
    "save_solo_bbox_npz",
    "smooth_and_calibrate_blendshapes",
    "track_solo_actor_bboxes",
    "validate_bundle",
]
