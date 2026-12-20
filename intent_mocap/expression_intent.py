"""Facial Expression, Iris Gaze, Facing-Direction Dissociation & Semantic Intent Extractor.

Converts raw per-frame MediaPipe ARKit blendshapes (52 weights), iris gaze channels,
3D head rotation matrices, optional SMPL-H body poses, and optional 2D hand keypoints
into temporally clean, actor-agnostic human performance intent (`intent_beats.json` +
calibrated `face_expressions.npz`).

Key design rules:
  - Neutral-baseline calibration (optional quiet percentile or explicit neutral frame)
    removes resting-face bias so stylized rigs do not inherit constant frowns/squints.
  - Pure NumPy/SciPy (zero GPU/CV dependencies) so downstream tools & CI test it cleanly.
  - Scale-invariant face-bbox units for all hand-on-face / wave / sweep / under-chin
    gestures — never hardcoded pixel thresholds or clip frame numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d, label, maximum_filter1d

# Standard 52 ARKit / MediaPipe FaceLandmarker blendshape ordering (excluding _neutral).
ARKIT_BLENDSHAPES: tuple[str, ...] = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
)


def _rotmat_to_head_euler_deg(rot_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert OpenGL head rotation matrices `(T, 3, 3)` (`+X` left, `+Y` up, `+Z` gaze) to `(pitch, yaw, roll)` deg.

    Positive `yaw` = actor looks toward viewer-right / actor-left (`+X`).
    Positive `pitch` = actor tilts nose UP (`+Y`).
    Positive `roll` = actor tilts crown toward viewer-right / actor-left (`+X`).
    """
    r = np.asarray(rot_mats, dtype=np.float64)
    gaze = r[:, :, 2]
    up = r[:, :, 1]
    yaw = np.degrees(np.arctan2(gaze[:, 0], np.maximum(gaze[:, 2], 1e-6)))
    horiz = np.hypot(gaze[:, 0], gaze[:, 2])
    pitch = np.degrees(np.arctan2(gaze[:, 1], np.maximum(horiz, 1e-6)))
    roll = np.degrees(np.arctan2(up[:, 0], np.maximum(np.hypot(up[:, 1], up[:, 2]), 1e-6)))
    # Preserve sign across head tilts: project up onto head's nominal right vector in screen plane
    right_ref = np.cross(np.array([0.0, 1.0, 0.0]), gaze)
    rn = np.linalg.norm(right_ref, axis=1, keepdims=True)
    right_ref = np.where(rn > 1e-4, right_ref / np.maximum(rn, 1e-6), np.array([1.0, 0.0, 0.0]))
    roll = np.degrees(np.arctan2(np.sum(up * right_ref, axis=1), np.maximum(up[:, 1], 1e-6)))
    return pitch, yaw, roll


def smooth_and_calibrate_blendshapes(
    blendshapes: np.ndarray,
    blendshape_names: Sequence[str],
    conf: np.ndarray,
    *,
    smooth_sigma: float = 1.0,
    deadzone: float = 0.02,
    subtract_baseline_pct: float = 0.0,
) -> np.ndarray:
    """Smooth valid ARKit blendshape trajectories, holding blinks crisp and suppressing tracker jitter.

    Blends out low-confidence frames smoothly toward `0.0` (neutral) so hidden faces never
    freeze a wide-open jaw or half-blink on the target rig.
    """
    bs = np.clip(np.asarray(blendshapes, dtype=np.float64), 0.0, 1.0)
    t_len, n_bs = bs.shape
    c = np.clip(np.asarray(conf, dtype=np.float64), 0.0, 1.0)
    valid = c > 0.25

    out = bs.copy()
    names_l = [n.lower() for n in blendshape_names]
    if subtract_baseline_pct > 0.0 and np.any(valid):
        for j, nm in enumerate(names_l):
            # Never subtract baseline from blinks or eye-look gaze channels!
            if "blink" in nm or "eyelook" in nm:
                continue
            base = float(np.percentile(out[valid, j], subtract_baseline_pct))
            out[:, j] = np.clip((out[:, j] - base) / max(1.0 - base, 0.2), 0.0, 1.0)

    # Interpolate brief gaps cleanly, weight toward 0 on unconfident frames
    idx = np.arange(t_len)
    if np.any(valid) and not np.all(valid):
        vi = idx[valid]
        for j in range(n_bs):
            out[:, j] = np.interp(idx, vi, out[vi, j], left=out[vi[0], j], right=out[vi[-1], j])
    gate = np.clip((c - 0.15) / 0.35, 0.0, 1.0)
    out *= gate[:, None]

    # Fast smoothing on blinks (preserve crisp 3-5 frame closures!), gentler on expression channels
    for j, nm in enumerate(names_l):
        sig = min(0.55, smooth_sigma) if ("blink" in nm or "jawopen" in nm) else smooth_sigma
        if sig > 1e-3 and t_len >= 4:
            out[:, j] = gaussian_filter1d(out[:, j], sigma=sig, mode="nearest")

    if deadzone > 0.0:
        for j, nm in enumerate(names_l):
            if "blink" in nm or "eyelook" in nm:
                continue
            out[:, j] = np.where(out[:, j] < deadzone, 0.0, out[:, j])

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def compute_eye_gaze_from_blendshapes(
    blendshapes: np.ndarray,
    blendshape_names: Sequence[str],
) -> dict[str, np.ndarray]:
    """Extract clean bilateral iris gaze `(yaw_lr, pitch_ud)` signals in `[-1, +1]`.

    Convention (matching OpenGL camera-facing actor):
      - `eye_gaze_lr > 0`: eyes glance toward actor-left / viewer-right (`+X`)
      - `eye_gaze_ud > 0`: eyes glance UP (`+Y`)
    """
    name_to_idx = {str(n): i for i, n in enumerate(blendshape_names)}
    t_len = int(blendshapes.shape[0])

    def _get(key: str) -> np.ndarray:
        idx = name_to_idx.get(key)
        if idx is None:
            return np.zeros((t_len,), dtype=np.float64)
        return np.asarray(blendshapes[:, idx], dtype=np.float64)

    # Left eye looking left (viewer-right) = eyeLookOutLeft; right eye looking left = eyeLookInRight.
    left_lr = _get("eyeLookOutLeft") - _get("eyeLookInLeft")
    right_lr = _get("eyeLookInRight") - _get("eyeLookOutRight")
    left_ud = _get("eyeLookUpLeft") - _get("eyeLookDownLeft")
    right_ud = _get("eyeLookUpRight") - _get("eyeLookDownRight")

    gaze_lr = np.stack([left_lr, right_lr], axis=-1)
    gaze_ud = np.stack([left_ud, right_ud], axis=-1)
    mean_lr = np.clip(0.5 * (left_lr + right_lr), -1.0, 1.0)
    mean_ud = np.clip(0.5 * (left_ud + right_ud), -1.0, 1.0)
    return {
        "eye_gaze_lr": np.clip(gaze_lr, -1.0, 1.0).astype(np.float32),
        "eye_gaze_ud": np.clip(gaze_ud, -1.0, 1.0).astype(np.float32),
        "eye_yaw_deg": (mean_lr * 28.0).astype(np.float32),
        "eye_pitch_deg": (mean_ud * 20.0).astype(np.float32),
    }


def classify_facing_and_camera_intent(
    head_rot_cam: np.ndarray,
    head_conf: np.ndarray,
    *,
    eye_yaw_deg: np.ndarray | None = None,
    eye_pitch_deg: np.ndarray | None = None,
    camera_angle_thresh_deg: float = 20.0,
    side_yaw_thresh_deg: float = 18.0,
    tilt_roll_thresh_deg: float = 12.0,
) -> dict[str, Any]:
    """Compute per-frame facing-direction intent & continuous `looking_at_camera` score in `[0, 1]`.

    Combines 3D head orientation with iris gaze (when available) so e.g. a performer whose
    head turns 18 deg right while eyes dart back to the lens STILL registers camera eye contact.
    """
    pitch, yaw, roll = _rotmat_to_head_euler_deg(head_rot_cam)
    c = np.clip(np.asarray(head_conf, dtype=np.float64), 0.0, 1.0)
    t_len = len(c)

    if eye_yaw_deg is not None and len(eye_yaw_deg) == t_len:
        total_yaw = yaw + np.asarray(eye_yaw_deg, dtype=np.float64)
    else:
        total_yaw = yaw
    if eye_pitch_deg is not None and len(eye_pitch_deg) == t_len:
        total_pitch = pitch + np.asarray(eye_pitch_deg, dtype=np.float64)
    else:
        total_pitch = pitch

    gaze_off_deg = np.hypot(total_yaw, total_pitch)
    cam_score = np.clip(1.0 - (gaze_off_deg - 6.0) / max(camera_angle_thresh_deg, 1.0), 0.0, 1.0)
    cam_score = cam_score * cam_score * (3.0 - 2.0 * cam_score)
    cam_score *= np.clip((c - 0.25) / 0.35, 0.0, 1.0)
    if t_len >= 4:
        cam_score = gaussian_filter1d(cam_score, sigma=1.2, mode="nearest")

    labels: list[str] = []
    for t in range(t_len):
        if c[t] < 0.25:
            labels.append("occluded")
        elif cam_score[t] >= 0.65:
            labels.append("camera_direct")
        elif yaw[t] >= side_yaw_thresh_deg:
            labels.append("facing_viewer_right")
        elif yaw[t] <= -side_yaw_thresh_deg:
            labels.append("facing_viewer_left")
        elif pitch[t] >= 16.0:
            labels.append("looking_up")
        elif pitch[t] <= -16.0:
            labels.append("looking_down")
        elif abs(roll[t]) >= tilt_roll_thresh_deg:
            labels.append("head_tilt_right" if roll[t] > 0.0 else "head_tilt_left")
        else:
            labels.append("forward_soft")

    return {
        "head_pitch_deg": pitch.astype(np.float32),
        "head_yaw_deg": yaw.astype(np.float32),
        "head_roll_deg": roll.astype(np.float32),
        "looking_at_camera": np.clip(cam_score, 0.0, 1.0).astype(np.float32),
        "facing_labels": labels,
    }


def _contiguous_episodes(mask: np.ndarray, min_len: int, close_gap: int = 1) -> list[tuple[int, int]]:
    if len(mask) == 0:
        return []
    m = np.asarray(mask, dtype=bool)
    if close_gap > 0:
        m = binary_closing(m, structure=np.ones(2 * close_gap + 1, dtype=bool))
    lab, count = label(m)
    out: list[tuple[int, int]] = []
    for k in range(1, count + 1):
        ids = np.flatnonzero(lab == k)
        if len(ids) >= min_len:
            out.append((int(ids[0]), int(ids[-1])))
    return out


def detect_intent_beats(
    *,
    fps: float,
    head_pose: Mapping[str, Any] | None = None,
    face_expressions: Mapping[str, Any] | None = None,
    wilor_hands: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Auto-detect semantic expression, gaze, facing, and hand-on-face beats in source time.

    All spatial thresholds are normalized by the detected face bbox height (`face_h`) so
    the exact same detector works on close-ups, 9:16 portrait reels, and 4K wide shots.
    """
    beats: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"fps": float(fps), "beats": beats}

    t_len = 0
    if head_pose is not None:
        t_len = int(len(head_pose["conf"]))
    elif face_expressions is not None:
        t_len = int(len(face_expressions["conf"]))
    elif wilor_hands is not None:
        t_len = int(len(wilor_hands["conf_L"]))
    summary["frames"] = t_len
    if t_len == 0:
        return summary

    def _add(kind: str, t0: int, t1: int, score: float, **meta: Any) -> None:
        beats.append({
            "kind": kind,
            "t_start": int(t0),
            "t_end": int(t1),
            "time_start_s": round(t0 / max(fps, 1e-4), 3),
            "time_end_s": round(t1 / max(fps, 1e-4), 3),
            "peak_score": round(float(score), 4),
            **meta,
        })

    # 1. Head facing & camera eye contact beats
    if head_pose is not None:
        eye_yaw = face_expressions.get("eye_yaw_deg") if face_expressions is not None else None
        eye_pitch = face_expressions.get("eye_pitch_deg") if face_expressions is not None else None
        facing = classify_facing_and_camera_intent(
            head_pose["head_rot_cam"],
            head_pose["conf"],
            eye_yaw_deg=eye_yaw,
            eye_pitch_deg=eye_pitch,
        )
        cam_s = facing["looking_at_camera"]
        yaw = facing["head_yaw_deg"]
        roll = facing["head_roll_deg"]
        head_c = np.asarray(head_pose["conf"], dtype=np.float64)
        for t0, t1 in _contiguous_episodes(cam_s >= 0.62, min_len=max(4, int(0.15 * fps))):
            _add("camera_glance", t0, t1, float(np.max(cam_s[t0 : t1 + 1])))
        for side_lbl, mask in [
            ("viewer_right", (yaw >= 18.0) & (head_c > 0.35)),
            ("viewer_left", (yaw <= -18.0) & (head_c > 0.35)),
        ]:
            for t0, t1 in _contiguous_episodes(mask, min_len=max(4, int(0.18 * fps))):
                _add("head_turn", t0, t1, float(np.max(np.abs(yaw[t0 : t1 + 1]))), direction=side_lbl)
        for side_lbl, mask in [
            ("tilt_right", (roll >= 12.0) & (head_c > 0.35)),
            ("tilt_left", (roll <= -12.0) & (head_c > 0.35)),
        ]:
            for t0, t1 in _contiguous_episodes(mask, min_len=max(4, int(0.18 * fps))):
                _add("head_tilt", t0, t1, float(np.max(np.abs(roll[t0 : t1 + 1]))), direction=side_lbl)
        summary["head_pitch_deg_range"] = [round(float(np.min(facing["head_pitch_deg"])), 2), round(float(np.max(facing["head_pitch_deg"])), 2)]
        summary["head_yaw_deg_range"] = [round(float(np.min(yaw)), 2), round(float(np.max(yaw)), 2)]
        summary["camera_glance_pct"] = round(100.0 * float(np.mean(cam_s >= 0.62)), 1)

    # 2. Facial expression beats (smile, smirk, brow raise, jaw open, blink)
    if face_expressions is not None and "blendshapes" in face_expressions:
        bs = np.asarray(face_expressions["blendshapes"], dtype=np.float64)
        names = [str(n) for n in face_expressions["blendshape_names"]]
        idx = {n: i for i, n in enumerate(names)}

        def _col(name: str) -> np.ndarray:
            return bs[:, idx[name]] if name in idx else np.zeros((t_len,), dtype=np.float64)

        smile = 0.5 * (_col("mouthSmileLeft") + _col("mouthSmileRight"))
        smirk_asym = np.abs(_col("mouthSmileLeft") - _col("mouthSmileRight"))
        brow_up = np.maximum(_col("browInnerUp"), 0.5 * (_col("browOuterUpLeft") + _col("browOuterUpRight")))
        brow_down = 0.5 * (_col("browDownLeft") + _col("browDownRight"))
        blink = 0.5 * (_col("eyeBlinkLeft") + _col("eyeBlinkRight"))
        jaw = _col("jawOpen")
        pucker = np.maximum(_col("mouthPucker"), _col("mouthFunnel"))

        for kind, sig, thr, min_s in [
            ("smile", smile, 0.30, 0.20),
            ("smirk", smirk_asym, 0.22, 0.16),
            ("brow_raise", brow_up, 0.28, 0.14),
            ("brow_furrow", brow_down, 0.28, 0.16),
            ("blink", blink, 0.48, 0.06),
            ("mouth_open", jaw, 0.30, 0.12),
            ("pucker", pucker, 0.30, 0.14),
        ]:
            for t0, t1 in _contiguous_episodes(sig >= thr, min_len=max(2, int(min_s * fps)), close_gap=0 if kind == "blink" else 1):
                _add(kind, t0, t1, float(np.max(sig[t0 : t1 + 1])))

    # 3. Hand-on-face / wave / sweep / under-chin beats (scale-invariant face bbox units!)
    if head_pose is not None and wilor_hands is not None:
        if "keypoints_2d_L" in wilor_hands and "keypoints_2d_R" in wilor_hands:
            box = np.asarray(head_pose["face_bbox"], dtype=np.float64)
            kp_check = np.asarray(wilor_hands["keypoints_2d_L"])
            if len(kp_check) != len(box):
                raise ValueError(
                    f"Clock mismatch: head_pose has {len(box)} frames while wilor_hands has {len(kp_check)} frames. "
                    "Pass videos/tracks on the same FPS/frame count."
                )
            fh = np.where((box[:, 3] - box[:, 1]) > 12.0, box[:, 3] - box[:, 1], np.nan)
            cx = 0.5 * (box[:, 0] + box[:, 2])
            cy = 0.5 * (box[:, 1] + box[:, 3])
            hc = np.asarray(head_pose["conf"], dtype=np.float64)

            for hand_name, side_sgn in [("Left", 1.0), ("Right", -1.0)]:
                sk = hand_name[0]
                kp = np.asarray(wilor_hands[f"keypoints_2d_{sk}"], dtype=np.float64)
                cf = np.asarray(wilor_hands[f"conf_{sk}"], dtype=np.float64)
                wx = side_sgn * (kp[:, 0, 0] - cx) / fh
                wy = (kp[:, 0, 1] - cy) / fh  # +down in image coords
                tip_up = (kp[:, 0, 1] - kp[:, 8, 1]) / fh

                # Wave: upright open hand off to side of head
                wave_m = (wx > 0.35) & (wx < 2.25) & (wy > 0.10) & (wy < 1.55) & (tip_up > 0.40) & (cf > 0.42) & (hc > 0.55)
                for t0, t1 in _contiguous_episodes(wave_m, min_len=max(6, int(0.35 * fps))):
                    _add(
                        "wave",
                        t0,
                        t1,
                        float(np.median(cf[t0 : t1 + 1])),
                        hand=hand_name,
                        median_offset_x_fh=round(float(np.nanmedian(wx[t0 : t1 + 1])), 3),
                        median_tip_y_fh=round(float(np.nanmedian((wy - tip_up)[t0 : t1 + 1])), 3),
                    )

                # Hand near cheek / forehead / lips (check fingertips 8=index, 12=middle and wrist 0)
                if kp.shape[1] >= 13:
                    mid_x = 0.5 * (kp[:, 8, 0] + kp[:, 12, 0])
                    mid_y = 0.5 * (kp[:, 8, 1] + kp[:, 12, 1])
                else:
                    mid_x, mid_y = kp[:, 0, 0], kp[:, 0, 1]
                fx_n = (mid_x - cx) / fh
                fy_n = (mid_y - cy) / fh
                cheek_m = (np.abs(fx_n) < 0.72) & (fy_n > -0.35) & (fy_n < 0.65) & (cf > 0.38) & (hc > 0.50)
                for t0, t1 in _contiguous_episodes(cheek_m, min_len=max(3, int(0.14 * fps))):
                    mx = float(np.nanmedian(fx_n[t0 : t1 + 1]))
                    my = float(np.nanmedian(fy_n[t0 : t1 + 1]))
                    if my < -0.15:
                        region = "forehead"
                    elif my > 0.32:
                        region = "chin"
                    elif abs(mx) < 0.22:
                        region = "lips"
                    else:
                        region = "cheek_viewer_right" if mx > 0.0 else "cheek_viewer_left"
                    _add(
                        "hand_on_face",
                        t0,
                        t1,
                        float(np.median(cf[t0 : t1 + 1])),
                        hand=hand_name,
                        region=region,
                        rel_xy_fh=[round(mx, 3), round(my, 3)],
                    )

            # Bilateral hands under chin
            kp_l = np.asarray(wilor_hands["keypoints_2d_L"], dtype=np.float64)[:, 0]
            kp_r = np.asarray(wilor_hands["keypoints_2d_R"], dtype=np.float64)[:, 0]
            cf_l = np.asarray(wilor_hands["conf_L"], dtype=np.float64)
            cf_r = np.asarray(wilor_hands["conf_R"], dtype=np.float64)
            d_lr = np.linalg.norm(kp_l - kp_r, axis=1) / fh
            xl = (kp_l[:, 0] - cx) / fh
            xr = (kp_r[:, 0] - cx) / fh
            yl = (kp_l[:, 1] - cy) / fh
            yr = (kp_r[:, 1] - cy) / fh
            chin_m = (
                (hc > 0.52) & (cf_l > 0.38) & (cf_r > 0.38)
                & (d_lr < 0.52)
                & (np.maximum(np.abs(xl), np.abs(xr)) < 0.48)
                & (np.maximum(yl, yr) < 1.45)
                & (np.minimum(yl, yr) > 0.52)
            )
            for t0, t1 in _contiguous_episodes(chin_m, min_len=max(3, int(0.12 * fps))):
                _add(
                    "hands_under_chin",
                    t0,
                    t1,
                    float(np.median(np.minimum(cf_l[t0 : t1 + 1], cf_r[t0 : t1 + 1]))),
                    median_dy_fh=round(float(np.nanmedian(0.5 * (yl[t0 : t1 + 1] + yr[t0 : t1 + 1]))), 3),
                )

    beats.sort(key=lambda b: (b["t_start"], b["kind"]))
    return summary


def save_intent_beats(path: Path, summary: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path
