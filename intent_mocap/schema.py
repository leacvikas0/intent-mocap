"""Strict schema validator & metadata inspector for `intent-mocap` Capture Bundle v1.0.

A synchronized single-character capture bundle contains:
  - `flowhmr_latest.npz` (required): `poses (T, 52, 3)` or `(T, 22, 3)`, `trans (T, 3)`,
    `mocap_framerate` scalar; optional `foot_contacts (T, 4)`, `local_joints_positions`.
  - `vggt_camera.npz` (optional): `K (T, 3, 3)` or `(3, 3)`, `camera_RT (T, 3, 4)` or `(T, 4, 4)`.
  - `wilor_hands.npz` (optional): `global_orient_L/R (T, 3, 3)`, `hand_pose_L/R (T, 15, 3, 3)`,
    `conf_L/R (T,)`, `keypoints_2d_L/R (T, 21, 2)`, `fps`.
  - `head_pose.npz` (optional): `head_rot_cam (T, 3, 3)`, `face_bbox (T, 4)`, `conf (T,)`, `fps`.
  - `face_expressions.npz` (optional): `blendshape_names (B,)`, `blendshapes (T, B)`,
    `eye_gaze_lr (T, 2)`, `eye_gaze_ud (T, 2)`, `looking_at_camera (T,)`, `conf (T,)`, `fps`.
  - `intent_beats.json` (optional): auto-detected semantic beats & facing-intent summary.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

BUNDLE_SCHEMA_VERSION = "intent-mocap-bundle/1.0"


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _check_finite(name: str, key: str, arr: np.ndarray, errors: list[str], allow_nan: bool = False) -> None:
    if not allow_nan and not np.all(np.isfinite(arr)):
        errors.append(f"{name}:{key} contains NaN/Inf values")


def validate_flowhmr_data(data: dict[str, np.ndarray]) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    if "poses" not in data or "trans" not in data:
        return ["flowhmr: missing required keys 'poses' and/or 'trans'"], {}
    poses = np.asarray(data["poses"])
    trans = np.asarray(data["trans"])
    if poses.ndim not in (2, 3):
        errors.append(f"flowhmr: unexpected poses ndim={poses.ndim}, shape={poses.shape}")
        return errors, {}
    t_len = int(poses.shape[0])
    if t_len < 1:
        errors.append("flowhmr: empty poses sequence")
    if trans.shape != (t_len, 3):
        errors.append(f"flowhmr: expected trans shape ({t_len}, 3), got {trans.shape}")
    _check_finite("flowhmr", "poses", poses, errors)
    _check_finite("flowhmr", "trans", trans, errors)

    fps = float(np.asarray(data["mocap_framerate"]).reshape(-1)[0]) if "mocap_framerate" in data else 30.0
    if not (5.0 <= fps <= 240.0):
        errors.append(f"flowhmr: unreasonable mocap_framerate={fps}")

    if "foot_contacts" in data:
        fc = np.asarray(data["foot_contacts"])
        if fc.shape[0] != t_len or fc.shape[-1] != 4:
            errors.append(f"flowhmr: expected foot_contacts ({t_len}, 4), got {fc.shape}")
        _check_finite("flowhmr", "foot_contacts", fc, errors)

    return errors, {"frames": t_len, "fps": fps, "poses_shape": list(poses.shape)}


def validate_wilor_data(data: dict[str, np.ndarray], expected_t: int | None = None) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    req = ("global_orient_L", "global_orient_R", "hand_pose_L", "hand_pose_R", "conf_L", "conf_R")
    missing = [k for k in req if k not in data]
    if missing:
        return [f"wilor: missing keys {missing}"], {}
    t_len = int(data["conf_L"].shape[0])
    if expected_t is not None and t_len != expected_t:
        errors.append(f"wilor: frame count {t_len} != expected {expected_t}")
    for side in ("L", "R"):
        go = np.asarray(data[f"global_orient_{side}"])
        hp = np.asarray(data[f"hand_pose_{side}"])
        cf = np.asarray(data[f"conf_{side}"])
        if go.shape != (t_len, 3, 3):
            errors.append(f"wilor: global_orient_{side} shape {go.shape} != ({t_len}, 3, 3)")
        if hp.shape != (t_len, 15, 3, 3):
            errors.append(f"wilor: hand_pose_{side} shape {hp.shape} != ({t_len}, 15, 3, 3)")
        if cf.shape != (t_len,):
            errors.append(f"wilor: conf_{side} shape {cf.shape} != ({t_len},)")
    fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else 30.0
    valid_l = int(np.sum(np.asarray(data["conf_L"]) > 0.25))
    valid_r = int(np.sum(np.asarray(data["conf_R"]) > 0.25))
    return errors, {"frames": t_len, "fps": fps, "valid_L": valid_l, "valid_R": valid_r}


def validate_head_data(data: dict[str, np.ndarray], expected_t: int | None = None) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    req = ("head_rot_cam", "face_bbox", "conf")
    missing = [k for k in req if k not in data]
    if missing:
        return [f"head: missing keys {missing}"], {}
    t_len = int(data["conf"].shape[0])
    if expected_t is not None and t_len != expected_t:
        errors.append(f"head: frame count {t_len} != expected {expected_t}")
    if data["head_rot_cam"].shape != (t_len, 3, 3):
        errors.append(f"head: head_rot_cam shape {data['head_rot_cam'].shape} != ({t_len}, 3, 3)")
    if data["face_bbox"].shape != (t_len, 4):
        errors.append(f"head: face_bbox shape {data['face_bbox'].shape} != ({t_len}, 4)")
    _check_finite("head", "head_rot_cam", np.asarray(data["head_rot_cam"]), errors)
    fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else 30.0
    valid = int(np.sum(np.asarray(data["conf"]) > 0.25))
    return errors, {"frames": t_len, "fps": fps, "valid_frames": valid}


def validate_face_expressions_data(
    data: dict[str, np.ndarray], expected_t: int | None = None
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    req = ("blendshape_names", "blendshapes", "conf")
    missing = [k for k in req if k not in data]
    if missing:
        return [f"face_expressions: missing keys {missing}"], {}
    bs = np.asarray(data["blendshapes"])
    names = np.asarray(data["blendshape_names"])
    t_len = int(bs.shape[0])
    if expected_t is not None and t_len != expected_t:
        errors.append(f"face_expressions: frame count {t_len} != expected {expected_t}")
    if bs.ndim != 2 or bs.shape[1] != len(names):
        errors.append(f"face_expressions: blendshapes {bs.shape} mismatch with {len(names)} names")
    _check_finite("face_expressions", "blendshapes", bs, errors)
    if np.any(bs < -0.05) or np.any(bs > 1.05):
        errors.append("face_expressions: blendshape weights out of [0, 1] bounds")
    fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else 30.0
    gaze_present = "eye_gaze_lr" in data and "eye_gaze_ud" in data
    return errors, {
        "frames": t_len,
        "fps": fps,
        "num_blendshapes": int(len(names)),
        "has_iris_gaze": gaze_present,
        "valid_frames": int(np.sum(np.asarray(data["conf"]) > 0.25)),
    }


def validate_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Validate all synchronized streams inside a capture bundle directory."""
    errors: list[str] = []
    streams: dict[str, Any] = {}
    if not bundle_dir.is_dir():
        return {"ok": False, "schema": BUNDLE_SCHEMA_VERSION, "errors": [f"Not a directory: {bundle_dir}"], "streams": {}}

    flow_path = bundle_dir / "flowhmr_latest.npz"
    expected_t: int | None = None
    expected_fps: float | None = None
    if flow_path.is_file():
        fe, fm = validate_flowhmr_data(_load_npz(flow_path))
        errors.extend(fe)
        streams["flowhmr"] = fm
        expected_t = fm.get("frames")
        expected_fps = fm.get("fps")
    else:
        errors.append("Missing required flowhmr_latest.npz")

    for key, fname, fn in [
        ("wilor_hands", "wilor_hands.npz", validate_wilor_data),
        ("head_pose", "head_pose.npz", validate_head_data),
        ("face_expressions", "face_expressions.npz", validate_face_expressions_data),
    ]:
        p = bundle_dir / fname
        if p.is_file():
            se, sm = fn(_load_npz(p), expected_t=expected_t)
            errors.extend(se)
            streams[key] = sm
            if expected_fps is not None and "fps" in sm and abs(sm["fps"] - expected_fps) > 0.05:
                errors.append(f"{key}: fps {sm['fps']} != flowhmr fps {expected_fps}")

    beats_path = bundle_dir / "intent_beats.json"
    if beats_path.is_file():
        try:
            beats_obj = json.loads(beats_path.read_text(encoding="utf-8"))
            streams["intent_beats"] = {"count": len(beats_obj.get("beats", []))}
        except Exception as exc:
            errors.append(f"intent_beats.json parse error: {exc}")

    return {
        "ok": len(errors) == 0,
        "schema": BUNDLE_SCHEMA_VERSION,
        "errors": errors,
        "streams": streams,
    }
