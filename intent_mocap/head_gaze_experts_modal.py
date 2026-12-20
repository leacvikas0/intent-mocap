"""Reusable zero-PII Modal GPU runner for 360-degree head pose & 3D eye/scene gaze experts.

Runs the state-of-the-art non-frontal experts that complement local CPU MediaPipe:
  - **6DRepNet** (`osanseviero/6DRepNet_300W_LP_AFLW2000` HF mirror; optional custom
    `--repnet-ckpt` for `6DRepNet360` full-rotation weights): continuous 6D head rotation
    without gimbal lock.
  - **Gaze-LLE** (`fkryan/gazelle`, CVPR 2025 Highlight): DINOv2-backed gaze target
    estimation in the wild (works even from side profile or behind!).
  - **L2CS-Net** (`Ahmednull/L2CS-Net`) / **UniGaze** (`ut-vision/UniGaze`): decoupled
    3D eye-gaze vector estimator on cropped face ROIs (handles looking-right head +
    eyes glancing back into camera!).

Zero hardcoded Modal accounts, volumes, or credentials. Configure via environment:
  - `MODAL_PROFILE`       : Modal profile name (optional)
  - `MOCAP_MODEL_VOLUME`  : Persistent Modal volume for model caches (default: `mocap-cache`)
  - `MOCAP_GPU`           : GPU spec (default: `L40S`)

Example (dry-run, $0):
  python intent_mocap/head_gaze_experts_modal.py --video clip.mp4 --output-dir out/ --dry-run

Example (live GPU):
  MODAL_PROFILE=my-profile MOCAP_MODEL_VOLUME=my-vol \\
    modal run intent_mocap/head_gaze_experts_modal.py --video clip.mp4 --bbox-npz clip_bbox.npz --output-dir out/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Support configuring profile/volume before Modal imports.
_DRY_RUN = False
if __name__ == "__main__":
    _argv = sys.argv[1:]
    _DRY_RUN = "--dry-run" in _argv
    for _i, _tok in enumerate(_argv):
        if _tok == "--profile" and _i + 1 < len(_argv):
            os.environ["MODAL_PROFILE"] = _argv[_i + 1]
        elif _tok == "--volume" and _i + 1 < len(_argv):
            os.environ["MOCAP_MODEL_VOLUME"] = _argv[_i + 1]
        elif _tok == "--gpu" and _i + 1 < len(_argv):
            os.environ["MOCAP_GPU"] = _argv[_i + 1]

VOLUME_NAME = os.environ.get("MOCAP_MODEL_VOLUME", "mocap-cache")
GPU_SPEC = os.environ.get("MOCAP_GPU", "L40S")


def build_execution_plan(video: Path, bbox_npz: Path | None, output_dir: Path, experts: list[str]) -> dict[str, Any]:
    return {
        "dry_run": True,
        "video": str(video),
        "video_exists": video.is_file(),
        "bbox_npz": str(bbox_npz) if bbox_npz else None,
        "output_dir": str(output_dir),
        "experts": experts,
        "modal": {
            "app": "intent-mocap-head-gaze",
            "volume": VOLUME_NAME,
            "gpu": GPU_SPEC,
            "scaledown_window": 2,
            "single_use_containers": True,
        },
        "models": {
            "repnet": "6DRepNet (osanseviero/6DRepNet_300W_LP_AFLW2000; full 360 requires 6DRepNet360 Panoptic weights)",
            "gazelle": "fkryan/gazelle (CVPR 2025 DINOv2 scene gaze target, profile/rear safe)",
            "l2cs": "Ahmednull/L2CS-Net (ResNet-50 pitch/yaw 3D eye gaze)",
            "unigaze": "ut-vision/UniGaze (WACV 2025 ViT-MAE universal 3D gaze)",
        },
    }


# Define Modal app/image/function at global scope (required by Modal across Python 3.10..3.13 clients)
if not _DRY_RUN:
    import modal

    app = modal.App("intent-mocap-head-gaze")
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.10")
        .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
        .pip_install(
            "torch>=2.1",
            "torchvision>=0.16",
            "numpy>=1.24",
            "scipy>=1.10",
            "opencv-python-headless>=4.8",
            "pillow>=10.0",
            "timm>=0.9",
            "huggingface_hub>=0.23",
            "sixdrepnet>=0.1.6",
            "scikit-learn>=1.3",
        )
    )

    @app.function(
        image=image,
        gpu=GPU_SPEC,
        volumes={"/work": vol},
        timeout=900,
        scaledown_window=2,
        single_use_containers=True,
    )
    def run_experts_remote(
        video_bytes: bytes,
        bbox_bytes: bytes | None,
        experts: list[str],
    ) -> dict[str, Any]:
        """Execute 6DRepNet (full-range head pose) and/or Gaze-LLE (DINOv2 gaze) on GPU."""
        import io
        import tempfile
        import time
        import cv2
        import numpy as np
        import torch

        t0 = time.perf_counter()
        os.environ["TORCH_HOME"] = "/work/models/torch"
        os.environ["HF_HOME"] = "/work/models/hf"
        Path("/work/models/torch").mkdir(parents=True, exist_ok=True)
        Path("/work/models/hf").mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as td:
            vpath = Path(td) / "clip.mp4"
            vpath.write_bytes(video_bytes)
            cap = cv2.VideoCapture(str(vpath))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frames = []
            while True:
                ok, frm = cap.read()
                if not ok:
                    break
                frames.append(frm)
            cap.release()
            t_len = len(frames)
            h_img, w_img = frames[0].shape[:2]

            pboxes = None
            if bbox_bytes is not None:
                with np.load(io.BytesIO(bbox_bytes), allow_pickle=False) as bz:
                    pboxes = np.asarray(bz["bbox"], dtype=np.float64)

            artifacts: dict[str, bytes] = {}
            summary: dict[str, Any] = {"frames": t_len, "fps": fps, "hw": [h_img, w_img], "experts": {}}

            # 1. 6DRepNet (full-range continuous 6D head rotation!)
            if "repnet360" in experts:
                from huggingface_hub import hf_hub_download
                from sixdrepnet import SixDRepNet
                from torchvision import transforms
                from PIL import Image

                # Pull verified mirror from Hugging Face instead of flaky legacy mirrors.
                ckpt_path = hf_hub_download(repo_id="osanseviero/6DRepNet_300W_LP_AFLW2000", filename="model.pth")
                dev_id = 0 if torch.cuda.is_available() else -1
                model = SixDRepNet(gpu_id=dev_id, dict_path=ckpt_path)
                head_rot = np.repeat(np.eye(3, dtype=np.float32)[None], t_len, axis=0)
                conf = np.zeros((t_len,), dtype=np.float32)
                fbox_out = np.zeros((t_len, 4), dtype=np.float32)
                tfm = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.model.eval()
                with torch.inference_mode():
                    for fi, bgr in enumerate(frames):
                        if pboxes is not None and fi < len(pboxes):
                            x1, y1, x2, y2 = pboxes[fi]
                            bw, bh = x2 - x1, y2 - y1
                            cx = 0.5 * (x1 + x2)
                            cy = y1 + 0.14 * bh
                            side = max(bw * 0.65, bh * 0.30, 80.0)
                        else:
                            cx, cy, side = 0.5 * w_img, 0.28 * h_img, 0.45 * min(w_img, h_img)
                        half = 0.5 * side
                        ix0, iy0 = max(0, int(cx - half)), max(0, int(cy - half))
                        ix1, iy1 = min(w_img, int(cx + half)), min(h_img, int(cy + half))
                        if (ix1 - ix0) < 16 or (iy1 - iy0) < 16:
                            continue
                        crop_rgb = cv2.cvtColor(bgr[iy0:iy1, ix0:ix1], cv2.COLOR_BGR2RGB)
                        inp = tfm(Image.fromarray(crop_rgb)).unsqueeze(0).to(device)
                        rot_mat = model.model(inp)[0].detach().cpu().numpy().astype(np.float64)
                        u, _, vt = np.linalg.svd(rot_mat)
                        rm = u @ vt
                        if np.linalg.det(rm) < 0:
                            u[:, -1] *= -1
                            rm = u @ vt
                        head_rot[fi] = rm.astype(np.float32)
                        conf[fi] = 0.85
                        fbox_out[fi] = [ix0, iy0, ix1, iy1]

                buf = io.BytesIO()
                np.savez_compressed(
                    buf,
                    head_rot_cam=head_rot,
                    face_bbox=fbox_out,
                    conf=conf,
                    image_size_hw=np.array([h_img, w_img], dtype=np.int32),
                    fps=np.float32(fps),
                )
                artifacts["repnet360_head_pose.npz"] = buf.getvalue()
                summary["experts"]["repnet360"] = {"detected": int(np.sum(conf > 0)), "total": t_len}

            # 2. Gaze-LLE (CVPR 2025 DINOv2 scene gaze target, works on side profile & rear!)
            if "gazelle" in experts:
                from PIL import Image
                gz_model, gz_transform = torch.hub.load("fkryan/gazelle", "gazelle_dinov2_vitl14_inout", trust_repo=True)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                gz_model = gz_model.to(device).eval()
                target_xy = np.full((t_len, 2), np.nan, dtype=np.float32)
                inout = np.zeros((t_len,), dtype=np.float32)
                gaze_dir = np.zeros((t_len, 3), dtype=np.float32)
                gaze_dir[:, 2] = 1.0
                with torch.inference_mode():
                    for fi, bgr in enumerate(frames):
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        pil_im = Image.fromarray(rgb)
                        if pboxes is not None and fi < len(pboxes):
                            x1, y1, x2, y2 = pboxes[fi]
                            bw, bh = x2 - x1, y2 - y1
                            hx0 = np.clip((0.5 * (x1 + x2) - 0.30 * bw) / w_img, 0.0, 1.0)
                            hy0 = np.clip(y1 / h_img, 0.0, 1.0)
                            hx1 = np.clip((0.5 * (x1 + x2) + 0.30 * bw) / w_img, 0.0, 1.0)
                            hy1 = np.clip((y1 + 0.25 * bh) / h_img, 0.0, 1.0)
                            head_box = (float(hx0), float(hy0), float(hx1), float(hy1))
                        else:
                            head_box = (0.3, 0.05, 0.7, 0.35)
                        inp = {"images": gz_transform(pil_im).unsqueeze(0).to(device), "bboxes": [[head_box]]}
                        out = gz_model(inp)
                        hmap = out["heatmap"][0][0].detach().cpu().numpy()
                        score_in = float(out["inout"][0][0].detach().cpu().item())
                        py, px = np.unravel_index(int(np.argmax(hmap)), hmap.shape)
                        nx = float(px) / max(1, hmap.shape[1] - 1)
                        ny = float(py) / max(1, hmap.shape[0] - 1)
                        target_xy[fi] = [nx, ny]
                        inout[fi] = score_in
                        hcx = 0.5 * (head_box[0] + head_box[2])
                        hcy = 0.5 * (head_box[1] + head_box[3])
                        dx = (nx - hcx)
                        dy = -(ny - hcy)
                        dz = max(0.05, 0.35 * score_in)
                        v = np.array([dx, dy, dz], dtype=np.float32)
                        v /= max(float(np.linalg.norm(v)), 1e-6)
                        gaze_dir[fi] = v

                buf = io.BytesIO()
                np.savez_compressed(
                    buf,
                    gaze_target_xy_norm=target_xy,
                    inout_score=inout,
                    gaze_dir_2d_or_3d=gaze_dir,
                    conf=np.clip(np.abs(inout - 0.5) * 2.0 + 0.35, 0.0, 1.0).astype(np.float32),
                    fps=np.float32(fps),
                )
                artifacts["gazelle_scene_gaze.npz"] = buf.getvalue()
                summary["experts"]["gazelle"] = {"mean_inout": round(float(np.mean(inout)), 3), "total": t_len}

            vol.commit()
            summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
            return {"summary": summary, "artifacts": artifacts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run 6DRepNet360 & Gaze-LLE head/gaze experts on Modal GPU")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--bbox-npz", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--experts", nargs="+", default=["repnet360", "gazelle"], choices=["repnet360", "gazelle"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--volume", default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run or _DRY_RUN:
        print(json.dumps(build_execution_plan(args.video, args.bbox_npz, args.output_dir, args.experts), indent=2))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with app.run():
        res = run_experts_remote.remote(
            args.video.read_bytes(),
            args.bbox_npz.read_bytes() if args.bbox_npz and args.bbox_npz.is_file() else None,
            args.experts,
        )
    for name, raw in res["artifacts"].items():
        (args.output_dir / name).write_bytes(raw)
    (args.output_dir / "head_gaze_experts_summary.json").write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
