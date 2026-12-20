"""Reusable zero-PII Modal batch runner for FlowHMR with continuous solo-actor bbox tracking.

Environment configuration (no hardcoded accounts, volumes, or paths):
  - `MODAL_PROFILE`       : Modal CLI profile name (optional, uses default profile if unset)
  - `MOCAP_FLOWHMR_VOL`   : Persistent Modal volume containing FlowHMR (default: `flowhmr-data`)
  - `MOCAP_FLOWHMR_ROOT`  : FlowHMR directory inside mounted `/work` (default: `/work/FlowHMR`)
  - `MOCAP_HF_SECRET`     : Modal secret name carrying HF_TOKEN (optional, empty string disables)
  - `MOCAP_GPU`           : Modal GPU type (default: `L40S`)

Example:
  MODAL_PROFILE=my-profile MOCAP_FLOWHMR_VOL=my-flowhmr-vol \\
    python cloud/modal_batch_flowhmr.py --videos clip1.mp4 clip2.mp4 --output-dir runs/batch
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SOLO_BBOX_REMOTE_PY = r'''import os, sys, math
import cv2
import numpy as np
import torch

flowhmr_root = os.environ.get("MOCAP_FLOWHMR_ROOT", "/work/FlowHMR")
sys.path.insert(0, flowhmr_root)
from flowhmr.utils.runtime_video_processing import VideoProcessor, build_human_detector

video_path, clip, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
det = build_human_detector(dev)
proc = VideoProcessor(detector=det)
work_vid = proc.transcode(video_path, backup_dir=out_dir, force_fps=30)

cap = cv2.VideoCapture(work_vid)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
diag = math.hypot(W, H)
raw_cands = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = det.run_human_detection(frame, det_cat_id=0, bbox_thr=0.22, nms_thr=0.35, default_to_full_image=False)
    cands = []
    if res is not None and len(res) > 0:
        for row in np.asarray(res, dtype=np.float32):
            x1, y1, x2, y2, sc = [float(v) for v in row[:5]]
            if (y2 - y1) >= 0.12 * H and (x2 - x1) >= 0.03 * W and sc >= 0.22:
                cands.append((x1, y1, x2, y2, sc))
    raw_cands.append(cands)
cap.release()

T = len(raw_cands)
assert T > 0, f"Empty video {work_vid}"
best_t, best_val, anchor = 0, -1.0, (0.0, 0.0, float(W), float(H), 1.0)
for t, cs in enumerate(raw_cands):
    for b in cs:
        val = b[4] * math.sqrt(max(0.0, (b[2] - b[0]) * (b[3] - b[1])) / max(W * H, 1.0))
        if val > best_val:
            best_t, best_val, anchor = t, val, b

chosen = [None] * T
chosen[best_t] = np.array(anchor[:4], dtype=np.float32)

def _walk(idxs, init_b):
    last_b, last_t = init_b.copy(), best_t
    for t in idxs:
        cs = raw_cands[t]
        if not cs:
            continue
        gap = max(1, abs(t - last_t))
        lcx, lcy = 0.5 * (last_b[0] + last_b[2]), 0.5 * (last_b[1] + last_b[3])
        la = max(1.0, (last_b[2] - last_b[0]) * (last_b[3] - last_b[1]))
        sig = 0.25 * diag * min(4.0, math.sqrt(float(gap)))
        pick, bv = None, -1.0
        for x1, y1, x2, y2, sc in cs:
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            a = max(1.0, (x2 - x1) * (y2 - y1))
            d = math.hypot(cx - lcx, cy - lcy)
            if gap <= 3 and d > 0.35 * diag and sc < 0.70:
                continue
            v = sc * math.exp(-0.5 * (d / sig) ** 2) * ((min(a, la) / max(a, la)) ** 0.35)
            if v > bv:
                bv, pick = v, (x1, y1, x2, y2)
        if pick is not None:
            chosen[t] = np.array(pick, dtype=np.float32)
            last_b, last_t = chosen[t], t

_walk(range(best_t + 1, T), chosen[best_t])
_walk(range(best_t - 1, -1, -1), chosen[best_t])
vi = np.array([i for i, b in enumerate(chosen) if b is not None], dtype=np.float32)
vb = np.stack([chosen[int(i)] for i in vi], axis=0)
tt = np.arange(T, dtype=np.float32)
arr = np.column_stack([np.interp(tt, vi, vb[:, k]) for k in range(4)]).astype(np.float32)
arr[:, [0, 2]] = np.clip(arr[:, [0, 2]], 0, W)
arr[:, [1, 3]] = np.clip(arr[:, [1, 3]], 0, H)
np.savez(f"{out_dir}/{clip}_bbox.npz", bbox=arr, start_end=np.array([0, T - 1], dtype=np.int64))
print(f"[solo-bbox] {clip}: T={T}, det={len(vi)}/{T}", flush=True)
'''


def build_plan(videos: list[Path], output_dir: Path, volume: str, flowhmr_root: str, gpu: str, vggt_interval: int) -> dict[str, Any]:
    return {
        "dry_run": True,
        "volume": volume,
        "flowhmr_root": flowhmr_root,
        "gpu": gpu,
        "vggt_interval": vggt_interval,
        "output_dir": str(output_dir),
        "clips": [{"clip": v.stem, "path": str(v), "exists": v.is_file()} for v in videos],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parameterized Modal batch FlowHMR runner with solo-actor bbox tracking")
    ap.add_argument("--videos", nargs="+", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--volume", default=os.environ.get("MOCAP_FLOWHMR_VOL", "flowhmr-data"))
    ap.add_argument("--flowhmr-root", default=os.environ.get("MOCAP_FLOWHMR_ROOT", "/work/FlowHMR"))
    ap.add_argument("--hf-secret", default=os.environ.get("MOCAP_HF_SECRET", ""))
    ap.add_argument("--gpu", default=os.environ.get("MOCAP_GPU", "L40S"))
    ap.add_argument("--vggt-interval", type=int, default=5)
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--python-bin", default="/venv_flowhmr/bin/python")
    ap.add_argument("--env-archive", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        print(json.dumps(build_plan(args.videos, args.output_dir, args.volume, args.flowhmr_root, args.gpu, args.vggt_interval), indent=2))
        return 0

    import modal

    app = modal.App("intent-mocap-batch")
    vol = modal.Volume.from_name(args.volume, create_if_missing=False)
    secrets = [modal.Secret.from_name(args.hf_secret)] if args.hf_secret else []
    image = modal.Image.from_registry("ubuntu:22.04", add_python="3.10").apt_install(
        "git", "curl", "zstd", "ffmpeg", "libgl1", "libglib2.0-0"
    )

    @app.function(
        image=image,
        gpu=args.gpu,
        volumes={"/work": vol},
        secrets=secrets,
        timeout=1800,
        scaledown_window=2,
        max_containers=max(1, args.max_parallel),
    )
    def run_clip(clip: str, video_bytes: bytes, root: str, py_bin: str, env_tar: str, vggt_iv: int) -> dict[str, bytes]:
        if env_tar and not Path(py_bin).exists():
            subprocess.run(["tar", "-C", "/", "-xf", env_tar], check=True)
        tmp = Path(f"/tmp/mocap_{clip}")
        tmp.mkdir(parents=True, exist_ok=True)
        vid = tmp / f"{clip}.mp4"
        vid.write_bytes(video_bytes)
        out_dir = Path(root) / "output" / clip
        out_dir.mkdir(parents=True, exist_ok=True)
        bbox_py = tmp / "solo_bbox.py"
        bbox_py.write_text(SOLO_BBOX_REMOTE_PY, encoding="utf-8")
        env = os.environ.copy()
        env["MOCAP_FLOWHMR_ROOT"] = root
        env["TORCH_HOME"] = f"{root}/torch_cache"
        env["HF_HOME"] = f"{root}/hf_cache"
        subprocess.run([py_bin, str(bbox_py), str(vid), clip, str(out_dir)], env=env, check=True)
        subprocess.run(
            [py_bin, "run_v2m_demo_generation.py", str(vid), "--postprocess", "--vggt_interval", str(vggt_iv)],
            cwd=root,
            env=env,
            check=True,
        )
        out: dict[str, bytes] = {}
        for name in ("flowhmr_latest.npz", f"{clip}_bbox.npz", f"{clip}_vggt_camera.npz", f"{clip}_30fps.mp4"):
            fp = out_dir / name
            if fp.is_file():
                out[name] = fp.read_bytes()
        return out

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with app.run():
        with ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as pool:
            futs = {
                pool.submit(
                    run_clip.remote,
                    v.stem,
                    v.read_bytes(),
                    args.flowhmr_root,
                    args.python_bin,
                    args.env_archive,
                    args.vggt_interval,
                ): v.stem
                for v in args.videos
            }
            for fut in as_completed(futs):
                clip = futs[fut]
                files = fut.result()
                cdir = args.output_dir / clip
                cdir.mkdir(parents=True, exist_ok=True)
                for fn, raw in files.items():
                    (cdir / fn).write_bytes(raw)
                print(f"[done] {clip}: saved {sorted(files.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
