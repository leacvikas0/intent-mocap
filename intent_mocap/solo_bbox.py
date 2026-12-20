"""Continuous solo-actor bounding-box tracker for fast action & martial-arts videos.

Replaces fragile ID-switching multi-object trackers (e.g. ByteTrack) on single-performer
clips where rapid spins, motion blur, or weapon occlusions otherwise drop 20-30% of frames.
The pure-Python/NumPy selection logic (`track_solo_actor_bboxes`) runs with zero vision
dependencies and is fully unit-testable on CPU.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

BBoxCand = tuple[float, float, float, float, float]  # (x1, y1, x2, y2, score)


def track_solo_actor_bboxes(
    raw_cands: Sequence[Sequence[BBoxCand]],
    width: int,
    height: int,
    *,
    min_score: float = 0.22,
    min_height_frac: float = 0.12,
    min_width_frac: float = 0.03,
    max_jump_diag_frac: float = 0.35,
    high_conf_override: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track one continuous primary performer bbox across all `T` frames with bidirectional walk.

    Returns:
      - `bbox`: `(T, 4)` float32 `[x1, y1, x2, y2]` clipped to `[0, width] x [0, height]`
      - `scores`: `(T,)` float32 detection score (`0.0` on linearly interpolated frames)
      - `valid_mask`: `(T,)` bool (`True` where backed by a detector box, `False` interpolated)
    """
    t_len = len(raw_cands)
    if t_len == 0:
        raise ValueError("raw_cands must be non-empty")
    w_f, h_f = float(width), float(height)
    diag = math.hypot(w_f, h_f)

    filtered: list[list[BBoxCand]] = []
    for cands in raw_cands:
        keep: list[BBoxCand] = []
        for row in cands:
            x1, y1, x2, y2, sc = (float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]))
            bw, bh = x2 - x1, y2 - y1
            if bh >= min_height_frac * h_f and bw >= min_width_frac * w_f and sc >= min_score:
                keep.append((x1, y1, x2, y2, sc))
        filtered.append(keep)

    # Anchor on the highest confidence * sqrt(area_frac) detection across the clip.
    best_t = 0
    best_anchor_val = -1.0
    anchor_box: BBoxCand = (0.0, 0.0, w_f, h_f, 1.0)
    for t, cands in enumerate(filtered):
        for box in cands:
            x1, y1, x2, y2, sc = box
            area = max(0.0, (x2 - x1) * (y2 - y1))
            val = sc * math.sqrt(area / max(w_f * h_f, 1.0))
            if val > best_anchor_val:
                best_anchor_val = val
                best_t = t
                anchor_box = box

    if best_anchor_val < 0.0:
        full = np.tile(np.array([[0.0, 0.0, w_f, h_f]], dtype=np.float32), (t_len, 1))
        return full, np.zeros((t_len,), dtype=np.float32), np.zeros((t_len,), dtype=bool)

    chosen: list[np.ndarray | None] = [None] * t_len
    scores = np.zeros((t_len,), dtype=np.float32)
    chosen[best_t] = np.array(anchor_box[:4], dtype=np.float32)
    scores[best_t] = float(anchor_box[4])

    def _walk(indices: range, init_box: np.ndarray) -> None:
        last_box = init_box.copy()
        last_t = best_t
        for t in indices:
            cands = filtered[t]
            if not cands:
                continue
            gap = max(1, abs(t - last_t))
            lcx = 0.5 * float(last_box[0] + last_box[2])
            lcy = 0.5 * float(last_box[1] + last_box[3])
            larea = max(1.0, float((last_box[2] - last_box[0]) * (last_box[3] - last_box[1])))
            sig = 0.25 * diag * min(4.0, math.sqrt(float(gap)))
            pick: BBoxCand | None = None
            best_val = -1.0
            for x1, y1, x2, y2, sc in cands:
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                area = max(1.0, (x2 - x1) * (y2 - y1))
                dist = math.hypot(cx - lcx, cy - lcy)
                if gap <= 3 and dist > max_jump_diag_frac * diag and sc < high_conf_override:
                    continue
                area_ratio = min(area, larea) / max(area, larea)
                val = sc * math.exp(-0.5 * (dist / max(sig, 1e-5)) ** 2) * (area_ratio ** 0.35)
                if val > best_val:
                    best_val = val
                    pick = (x1, y1, x2, y2, sc)
            if pick is not None:
                chosen[t] = np.array(pick[:4], dtype=np.float32)
                scores[t] = float(pick[4])
                last_box = chosen[t]
                last_t = t

    _walk(range(best_t + 1, t_len), chosen[best_t])
    _walk(range(best_t - 1, -1, -1), chosen[best_t])

    valid_idx = np.array([i for i, b in enumerate(chosen) if b is not None], dtype=np.int64)
    valid_boxes = np.stack([chosen[int(i)] for i in valid_idx], axis=0).astype(np.float64)
    all_t = np.arange(t_len, dtype=np.float64)
    interp = np.empty((t_len, 4), dtype=np.float32)
    for k in range(4):
        interp[:, k] = np.interp(
            all_t,
            valid_idx.astype(np.float64),
            valid_boxes[:, k],
            left=float(valid_boxes[0, k]),
            right=float(valid_boxes[-1, k]),
        ).astype(np.float32)

    interp[:, 0] = np.clip(interp[:, 0], 0.0, max(0.0, w_f - 1.0))
    interp[:, 1] = np.clip(interp[:, 1], 0.0, max(0.0, h_f - 1.0))
    interp[:, 2] = np.clip(interp[:, 2], 1.0, w_f)
    interp[:, 3] = np.clip(interp[:, 3], 1.0, h_f)
    valid_mask = np.isin(np.arange(t_len, dtype=np.int64), valid_idx)
    return interp, scores, valid_mask


def save_solo_bbox_npz(
    output_path: str,
    bbox: np.ndarray,
    scores: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> None:
    """Persist solo-actor bbox track in the exact schema expected by FlowHMR & WiLoR."""
    arr = np.asarray(bbox, dtype=np.float32)
    t_len = int(arr.shape[0])
    payload: dict[str, np.ndarray] = {
        "bbox": arr,
        "start_end": np.array([0, max(0, t_len - 1)], dtype=np.int64),
    }
    if scores is not None:
        payload["scores"] = np.asarray(scores, dtype=np.float32)
    if valid_mask is not None:
        payload["valid_mask"] = np.asarray(valid_mask, dtype=bool)
    np.savez(output_path, **payload)
