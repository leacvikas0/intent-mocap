"""Per-frame regime-routed SO(3) head-pose & 3D-gaze expert fusion (`intent-mocap`).

Uses the BEST estimator for the exact viewing moment instead of forcing one frontal tracker
to hallucinate through side profiles or rear turns:
  - Frontal (`|yaw| < 30 deg`, visible face): MediaPipe FaceLandmarker + UniGaze/L2CS-Net
  - Oblique / Profile (`30..95 deg` or cheek occlusion): 6DRepNet360 (full 360 continuous 6D)
    + UniGaze / Gaze-LLE (DINOv2 scene gaze target)
  - Rear / Occluded (`|yaw| > 95 deg` or missing face): SAM-3D-Body MHR cranial triad
    + 6DRepNet360 + Gaze-LLE head-prompted scene context

Combines experts via smooth geodesic weighted mean on SO(3) (zero pop/snap across transitions)
and keeps eye gaze decoupled from head orientation so side-eye / camera-glance beats stay exact.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def _smoothstep01(x: np.ndarray | float) -> np.ndarray | float:
    xc = np.clip(x, 0.0, 1.0)
    return xc * xc * (3.0 - 2.0 * xc)


def _project_so3(mat: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(mat)
    r = u @ vt
    if float(np.linalg.det(r)) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _geodesic_weighted_mean_so3(mats: list[np.ndarray], weights: list[float], iters: int = 4) -> np.ndarray:
    """Weighted Karcher mean on SO(3) initialized from the highest-weight expert."""
    valid = [(np.asarray(m, dtype=np.float64), float(w)) for m, w in zip(mats, weights) if w > 1e-6 and np.all(np.isfinite(m))]
    if not valid:
        return np.eye(3, dtype=np.float64)
    if len(valid) == 1:
        return _project_so3(valid[0][0])
    total_w = sum(w for _, w in valid)
    valid = [(m, w / total_w) for m, w in valid]
    r_mean = _project_so3(max(valid, key=lambda pair: pair[1])[0])
    for _ in range(iters):
        tan_sum = np.zeros(3, dtype=np.float64)
        for m, w in valid:
            delta = r_mean.T @ m
            tan_sum += w * Rotation.from_matrix(delta).as_rotvec()
        if float(np.linalg.norm(tan_sum)) < 1e-7:
            break
        r_mean = _project_so3(r_mean @ Rotation.from_rotvec(tan_sum).as_matrix())
    return r_mean


def _yaw_deg_from_gl_rot(rot: np.ndarray) -> np.ndarray:
    gaze = np.asarray(rot, dtype=np.float64)[:, :, 2]
    return np.degrees(np.arctan2(gaze[:, 0], gaze[:, 2]))


def fuse_adaptive_head_and_gaze(
    *,
    mediapipe_head: Mapping[str, Any] | None = None,
    repnet360_head: Mapping[str, Any] | None = None,
    sam3d_head: Mapping[str, Any] | None = None,
    gaze_3d: Mapping[str, Any] | None = None,
    gazelle: Mapping[str, Any] | None = None,
    smooth_sigma: float = 0.85,
) -> dict[str, Any]:
    """Adaptively route & fuse frontal, 360-profile, and rear head/gaze experts per frame.

    Returns a drop-in `head_pose`-compatible dict PLUS:
      - `expert_weights`: `(T, 3)` float32 `[mediapipe, repnet360, sam3d]`
      - `regime`: `(T,)` str labels (`"frontal"`, `"profile"`, `"rear"`, `"fallback"`)
      - `gaze_dir_cam`: `(T, 3)` float32 decoupled 3D eye-gaze unit vector (OpenGL cam frame)
      - `gaze_source`: `(T,)` str labels (`"unigaze"`, `"l2cs"`, `"gazelle"`, `"head_prior"`)
      - `routing_summary`: dict of regime percentages and expert utilization
    """
    ref = next((x for x in (repnet360_head, mediapipe_head, sam3d_head) if x is not None), None)
    if ref is None:
        raise ValueError("Provide at least one head pose expert (mediapipe_head, repnet360_head, or sam3d_head).")
    t_len = int(len(ref["conf"]))
    fps = float(np.asarray(ref.get("fps", 30.0)).reshape(-1)[0])
    img_hw = np.asarray(ref.get("image_size_hw", [1024, 768]), dtype=np.int32)

    def _unpack_head(src: Mapping[str, Any] | None):
        if src is None:
            return np.repeat(np.eye(3, dtype=np.float64)[None], t_len, axis=0), np.zeros(t_len), np.zeros((t_len, 4))
        return (
            np.asarray(src["head_rot_cam"], dtype=np.float64),
            np.clip(np.asarray(src["conf"], dtype=np.float64), 0.0, 1.0),
            np.asarray(src.get("face_bbox", np.zeros((t_len, 4))), dtype=np.float64),
        )

    r_mp, c_mp, fb_mp = _unpack_head(mediapipe_head)
    r_6d, c_6d, fb_6d = _unpack_head(repnet360_head)
    r_sm, c_sm, fb_sm = _unpack_head(sam3d_head)

    # Estimate yaw angle cleanly from the widest-range available expert first.
    if repnet360_head is not None:
        yaw_est = np.where(c_6d > 0.25, _yaw_deg_from_gl_rot(r_6d), _yaw_deg_from_gl_rot(r_sm if sam3d_head is not None else r_mp))
    elif sam3d_head is not None:
        yaw_est = np.where(c_sm > 0.25, _yaw_deg_from_gl_rot(r_sm), _yaw_deg_from_gl_rot(r_mp))
    else:
        yaw_est = _yaw_deg_from_gl_rot(r_mp)
    abs_yaw = np.abs(yaw_est)

    # Continuous regime weights: zero hard cutoffs!
    #   MediaPipe peaks at |yaw| <= 28 deg and fades to 0 by 58 deg.
    w_mp = c_mp * (1.0 - _smoothstep01((abs_yaw - 28.0) / 30.0))
    #   6DRepNet360 excels from 20 deg through full 360 profile/rear turns!
    w_6d = c_6d * (0.45 + 0.55 * _smoothstep01((abs_yaw - 18.0) / 22.0))
    #   SAM-3D-Body MHR cranial triad dominates rear/heavily-occluded turns (> 85 deg).
    w_sm = c_sm * (0.20 + 0.85 * _smoothstep01((abs_yaw - 75.0) / 35.0))

    if t_len >= 5:
        w_mp = gaussian_filter1d(w_mp, sigma=1.1, mode="nearest")
        w_6d = gaussian_filter1d(w_6d, sigma=1.1, mode="nearest")
        w_sm = gaussian_filter1d(w_sm, sigma=1.1, mode="nearest")

    r_fused = np.repeat(np.eye(3, dtype=np.float64)[None], t_len, axis=0)
    conf_out = np.zeros(t_len, dtype=np.float64)
    fbox_out = np.zeros((t_len, 4), dtype=np.float64)
    exp_w = np.zeros((t_len, 3), dtype=np.float64)
    regimes: list[str] = []

    for t in range(t_len):
        ws = [float(w_mp[t]), float(w_6d[t]), float(w_sm[t])]
        tot = sum(ws)
        if tot < 1e-4:
            regimes.append("fallback")
            continue
        exp_w[t] = np.array(ws, dtype=np.float64) / tot
        r_fused[t] = _geodesic_weighted_mean_so3([r_mp[t], r_6d[t], r_sm[t]], ws)
        conf_out[t] = float(np.clip(max(c_mp[t] * (abs_yaw[t] < 55.0), c_6d[t], c_sm[t]), 0.0, 1.0))

        if abs_yaw[t] < 32.0 and c_mp[t] >= 0.40:
            regimes.append("frontal")
        elif abs_yaw[t] <= 95.0:
            regimes.append("profile")
        else:
            regimes.append("rear")

        # Best available face bbox (prefer MediaPipe frontal, then 6DRepNet crop, then SAM3D)
        if c_mp[t] >= 0.35 and np.any(fb_mp[t] > 0):
            fbox_out[t] = fb_mp[t]
        elif c_6d[t] >= 0.25 and np.any(fb_6d[t] > 0):
            fbox_out[t] = fb_6d[t]
        elif c_sm[t] >= 0.25 and np.any(fb_sm[t] > 0):
            fbox_out[t] = fb_sm[t]

    # Temporal geodesic smoothing on valid segments (tangent-space Gaussian filter relative to previous anchor)
    if smooth_sigma > 1e-3 and t_len >= 5:
        q_arr = Rotation.from_matrix(r_fused).as_quat()
        for t in range(1, t_len):
            if float(np.dot(q_arr[t], q_arr[t - 1])) < 0.0:
                q_arr[t] = -q_arr[t]
        q_sm = gaussian_filter1d(q_arr, sigma=smooth_sigma, axis=0, mode="nearest")
        q_sm /= np.maximum(np.linalg.norm(q_sm, axis=1, keepdims=True), 1e-12)
        r_fused = Rotation.from_quat(q_sm).as_matrix()

    # Decoupled 3D gaze routing: UniGaze/L2CS (frontal/oblique) -> Gaze-LLE (profile/rear scene) -> head forward
    gaze_dir = r_fused[:, :, 2].copy()
    gaze_src: list[str] = ["head_prior"] * t_len
    g_3d_vec = np.asarray(gaze_3d["gaze_dir_cam"], dtype=np.float64) if gaze_3d is not None and "gaze_dir_cam" in gaze_3d else None
    g_3d_conf = np.clip(np.asarray(gaze_3d.get("conf", np.zeros(t_len)), dtype=np.float64), 0.0, 1.0) if gaze_3d is not None else np.zeros(t_len)
    g_3d_tag = str(gaze_3d.get("model", "unigaze")) if gaze_3d is not None else "none"

    g_lle_vec = np.asarray(gazelle["gaze_dir_2d_or_3d"], dtype=np.float64) if gazelle is not None and "gaze_dir_2d_or_3d" in gazelle else None
    g_lle_conf = np.clip(np.asarray(gazelle.get("conf", np.zeros(t_len)), dtype=np.float64), 0.0, 1.0) if gazelle is not None else np.zeros(t_len)

    for t in range(t_len):
        use_3d = g_3d_vec is not None and g_3d_conf[t] >= 0.35 and abs_yaw[t] <= 80.0
        use_lle = g_lle_vec is not None and g_lle_conf[t] >= 0.30
        if use_3d:
            v = g_3d_vec[t]
            vn = float(np.linalg.norm(v))
            if vn > 1e-5:
                v_u = v / vn
                # Blend in Gaze-LLE scene-target direction smoothly on wide oblique angles (55..80 deg)
                if use_lle and abs_yaw[t] > 55.0:
                    bl = float(_smoothstep01((abs_yaw[t] - 55.0) / 25.0))
                    vl = g_lle_vec[t] / max(float(np.linalg.norm(g_lle_vec[t])), 1e-5)
                    v_u = (1.0 - bl) * v_u + bl * vl
                    v_u /= max(float(np.linalg.norm(v_u)), 1e-5)
                    gaze_src[t] = f"{g_3d_tag}+gazelle"
                else:
                    gaze_src[t] = g_3d_tag
                gaze_dir[t] = v_u
        elif use_lle:
            vl = g_lle_vec[t]
            vn = float(np.linalg.norm(vl))
            if vn > 1e-5:
                gaze_dir[t] = vl / vn
                gaze_src[t] = "gazelle"

    # Summary stats
    n_f = max(1, t_len)
    summary = {
        "frames": t_len,
        "regime_pct": {
            k: round(100.0 * sum(1 for r in regimes if r == k) / n_f, 1)
            for k in ("frontal", "profile", "rear", "fallback")
        },
        "mean_expert_weight": {
            "mediapipe": round(float(np.mean(exp_w[:, 0])), 3),
            "repnet360": round(float(np.mean(exp_w[:, 1])), 3),
            "sam3d": round(float(np.mean(exp_w[:, 2])), 3),
        },
        "gaze_source_pct": {
            k: round(100.0 * sum(1 for g in gaze_src if g == k) / n_f, 1)
            for k in sorted(set(gaze_src))
        },
    }

    return {
        "head_rot_cam": r_fused.astype(np.float32),
        "face_bbox": fbox_out.astype(np.float32),
        "conf": conf_out.astype(np.float32),
        "expert_weights": exp_w.astype(np.float32),
        "regime": np.array(regimes),
        "gaze_dir_cam": gaze_dir.astype(np.float32),
        "gaze_source": np.array(gaze_src),
        "image_size_hw": img_hw,
        "fps": np.float32(fps),
        "routing_summary": summary,
    }
