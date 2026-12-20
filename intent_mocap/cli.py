"""Command-line interface for `intent-mocap` (video -> 3D body, hands, head, gaze, expressions & intent beats)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from intent_mocap.expression_intent import (
    ARKIT_BLENDSHAPES,
    classify_facing_and_camera_intent,
    compute_eye_gaze_from_blendshapes,
    detect_intent_beats,
    save_intent_beats,
    smooth_and_calibrate_blendshapes,
)
from intent_mocap.schema import validate_bundle


def _load_npz(path: Path | None) -> dict[str, np.ndarray] | None:
    if path is None or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def cmd_capture_head(args: argparse.Namespace) -> int:
    from intent_mocap.head_capture import capture_video_head_pose

    rep = capture_video_head_pose(
        Path(args.video),
        Path(args.output),
        bbox_path=Path(args.bbox) if args.bbox else None,
        debug_sheet=Path(args.debug_sheet) if args.debug_sheet else None,
        crop_size=args.crop_size,
        min_detection_confidence=args.min_det_conf,
        min_presence_confidence=args.min_det_conf,
        overwrite=args.overwrite,
        capture_expressions=not args.no_expressions,
        expressions_output_npz=Path(args.expressions_out) if args.expressions_out else None,
    )
    print(json.dumps(rep, indent=2))
    return 0


def cmd_extract_intent(args: argparse.Namespace) -> int:
    head = _load_npz(Path(args.head_pose)) if args.head_pose else None
    expr = _load_npz(Path(args.face_expressions)) if args.face_expressions else None
    hands = _load_npz(Path(args.wilor_hands)) if args.wilor_hands else None
    fps = args.fps
    if fps is None:
        for obj in (head, expr, hands):
            if obj is not None and "fps" in obj:
                fps = float(np.asarray(obj["fps"]).reshape(-1)[0])
                break
    fps = float(fps or 30.0)
    summary = detect_intent_beats(fps=fps, head_pose=head, face_expressions=expr, wilor_hands=hands)
    out = save_intent_beats(Path(args.output), summary)
    print(json.dumps({"ok": True, "output": str(out), "beat_count": len(summary["beats"]), "beats": summary["beats"]}, indent=2))
    return 0


def cmd_fuse_head(args: argparse.Namespace) -> int:
    """Fuse frontal MediaPipe, 6DRepNet, optional SAM-3D-Body, and Gaze-LLE outputs into one drop-in NPZ."""
    from intent_mocap.adaptive_head_gaze import fuse_adaptive_head_and_gaze

    mp = _load_npz(Path(args.mediapipe)) if args.mediapipe else None
    rp = _load_npz(Path(args.repnet)) if args.repnet else None
    sm = _load_npz(Path(args.sam3d)) if args.sam3d else None
    g3 = _load_npz(Path(args.gaze_3d)) if args.gaze_3d else None
    gz = _load_npz(Path(args.gazelle)) if args.gazelle else None
    fused = fuse_adaptive_head_and_gaze(
        mediapipe_head=mp,
        repnet360_head=rp,
        sam3d_head=sm,
        gaze_3d=g3,
        gazelle=gz,
        smooth_sigma=args.smooth_sigma,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_kw = {k: v for k, v in fused.items() if k != "routing_summary"}
    np.savez_compressed(out, **save_kw)
    print(json.dumps({"ok": True, "output": str(out), "routing_summary": fused["routing_summary"]}, indent=2))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    res = validate_bundle(Path(args.bundle_dir))
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


def cmd_demo_synthetic(args: argparse.Namespace) -> int:
    """Create a tiny synthetic capture bundle demonstrating gaze, smile, wave & chin beats."""
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_len, fps = 90, 30.0
    t = np.linspace(0.0, (t_len - 1) / fps, t_len)

    # Synthetic FlowHMR body
    poses = np.zeros((t_len, 52, 3), dtype=np.float32)
    trans = np.zeros((t_len, 3), dtype=np.float32)
    trans[:, 1] = 0.92
    fc = np.ones((t_len, 4), dtype=np.float32)
    np.savez_compressed(out / "flowhmr_latest.npz", poses=poses, trans=trans, foot_contacts=fc, mocap_framerate=np.float32(fps))

    # Synthetic head pose: looks right (0.45 rad) then glances straight at camera then tilts
    rot_mats = np.repeat(np.eye(3, dtype=np.float32)[None], t_len, axis=0)
    yaw = np.zeros(t_len)
    yaw[5:30] = 0.48
    yaw[35:60] = 0.02
    roll = np.zeros(t_len)
    roll[62:85] = 0.30
    for i in range(t_len):
        cy, sy = np.cos(yaw[i]), np.sin(yaw[i])
        cr, sr = np.cos(roll[i]), np.sin(roll[i])
        r_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        r_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
        rot_mats[i] = (r_yaw @ r_roll).astype(np.float32)
    fbox = np.tile(np.array([260.0, 120.0, 380.0, 260.0], dtype=np.float32), (t_len, 1))
    conf = np.full((t_len,), 0.95, dtype=np.float32)
    np.savez_compressed(out / "head_pose.npz", head_rot_cam=rot_mats, face_bbox=fbox, conf=conf, image_size_hw=np.array([720, 640], dtype=np.int32), fps=np.float32(fps))

    # Synthetic ARKit blendshapes: smile + brow raise + blink + eye glance back to lens
    names = list(ARKIT_BLENDSHAPES)
    bs = np.zeros((t_len, len(names)), dtype=np.float32)
    idx = {n: i for i, n in enumerate(names)}
    smile_env = np.exp(-0.5 * ((t - 1.5) / 0.35) ** 2)
    bs[:, idx["mouthSmileLeft"]] = 0.72 * smile_env
    bs[:, idx["mouthSmileRight"]] = 0.68 * smile_env
    bs[:, idx["browInnerUp"]] = 0.55 * np.exp(-0.5 * ((t - 1.8) / 0.25) ** 2)
    bs[22:25, idx["eyeBlinkLeft"]] = 0.92
    bs[22:25, idx["eyeBlinkRight"]] = 0.92
    bs[10:25, idx["eyeLookInLeft"]] = 0.45
    bs[10:25, idx["eyeLookOutRight"]] = 0.45
    bs_sm = smooth_and_calibrate_blendshapes(bs, names, conf)
    gaze = compute_eye_gaze_from_blendshapes(bs_sm, names)
    facing = classify_facing_and_camera_intent(rot_mats, conf, eye_yaw_deg=gaze["eye_yaw_deg"], eye_pitch_deg=gaze["eye_pitch_deg"])
    np.savez_compressed(
        out / "face_expressions.npz",
        blendshape_names=np.array(names),
        blendshapes=bs_sm,
        **gaze,
        head_pitch_deg=facing["head_pitch_deg"],
        head_yaw_deg=facing["head_yaw_deg"],
        head_roll_deg=facing["head_roll_deg"],
        looking_at_camera=facing["looking_at_camera"],
        conf=conf,
        fps=np.float32(fps),
    )

    summary = detect_intent_beats(
        fps=fps,
        head_pose={"head_rot_cam": rot_mats, "face_bbox": fbox, "conf": conf},
        face_expressions={"blendshape_names": names, "blendshapes": bs_sm, "conf": conf, **gaze},
    )
    save_intent_beats(out / "intent_beats.json", summary)
    val = validate_bundle(out)
    print(json.dumps({"demo_dir": str(out), "validation": val, "beats": summary["beats"]}, indent=2))
    return 0 if val["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="intent-mocap", description="Synchronized 3D body, hand, head, gaze & facial-expression intent capture.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_head = sub.add_parser("capture-head", help="Extract 3D head pose, 52 ARKit blendshapes & iris gaze on CPU ($0).")
    p_head.add_argument("--video", required=True)
    p_head.add_argument("--output", required=True)
    p_head.add_argument("--expressions-out", default=None)
    p_head.add_argument("--bbox", default=None)
    p_head.add_argument("--debug-sheet", default=None)
    p_head.add_argument("--crop-size", type=int, default=320)
    p_head.add_argument("--min-det-conf", type=float, default=0.55)
    p_head.add_argument("--no-expressions", action="store_true")
    p_head.add_argument("--overwrite", action="store_true")
    p_head.set_defaults(func=cmd_capture_head)

    p_int = sub.add_parser("extract-intent", help="Detect semantic gaze, facing, expression & hand-on-face beats.")
    p_int.add_argument("--head-pose", default=None)
    p_int.add_argument("--face-expressions", default=None)
    p_int.add_argument("--wilor-hands", default=None)
    p_int.add_argument("--fps", type=float, default=None)
    p_int.add_argument("--output", required=True)
    p_int.set_defaults(func=cmd_extract_intent)

    p_val = sub.add_parser("validate", help="Validate a capture bundle directory against schema v1.0.")
    p_val.add_argument("bundle_dir")
    p_val.set_defaults(func=cmd_validate)

    p_fuse = sub.add_parser("fuse-head", help="Fuse MediaPipe, 6DRepNet, SAM-3D, and Gaze-LLE into one head_pose NPZ.")
    p_fuse.add_argument("--mediapipe", default=None)
    p_fuse.add_argument("--repnet", default=None)
    p_fuse.add_argument("--sam3d", default=None)
    p_fuse.add_argument("--gaze-3d", default=None)
    p_fuse.add_argument("--gazelle", default=None)
    p_fuse.add_argument("--smooth-sigma", type=float, default=0.85)
    p_fuse.add_argument("--output", required=True)
    p_fuse.set_defaults(func=cmd_fuse_head)

    p_demo = sub.add_parser("demo-synthetic", help="Generate & validate a tiny synthetic intent capture bundle.")
    p_demo.add_argument("--output-dir", default="runs/demo_bundle")
    p_demo.set_defaults(func=cmd_demo_synthetic)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
