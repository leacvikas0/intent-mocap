"""Unit tests for adaptive per-frame regime-routed head pose & 3D gaze expert fusion."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from intent_mocap.adaptive_head_gaze import fuse_adaptive_head_and_gaze


def _rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


class TestAdaptiveHeadGaze(unittest.TestCase):
    def test_routes_frontal_profile_rear_smoothly_with_decoupled_gaze(self) -> None:
        # Sweep true yaw: 0 deg (frontal) -> 60 deg (profile) -> 130 deg (rear)
        yaws = np.concatenate([np.full(10, 4.0), np.full(10, 62.0), np.full(10, 130.0)])
        t_len = len(yaws)
        # MediaPipe good on frontal, collapses toward identity on profile/rear
        r_mp = np.stack([_rot_y(y) if abs(y) < 35 else np.eye(3, dtype=np.float32) for y in yaws])
        c_mp = np.array([0.98 if abs(y) < 35 else 0.15 for y in yaws], dtype=np.float32)
        # 6DRepNet360 tracks full 360 cleanly
        r_6d = np.stack([_rot_y(y) for y in yaws])
        c_6d = np.full(t_len, 0.90, dtype=np.float32)
        # SAM-3D-Body tracks rear strongly
        r_sm = np.stack([_rot_y(y) for y in yaws])
        c_sm = np.full(t_len, 0.92, dtype=np.float32)

        # Gaze-LLE points slightly viewer-right even on rear turn
        gz_dir = np.tile(np.array([[0.6, 0.1, 0.79]], dtype=np.float32), (t_len, 1))
        gz_conf = np.full(t_len, 0.85, dtype=np.float32)
        # UniGaze points directly at lens on frontal & profile
        ug_dir = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (t_len, 1))
        ug_conf = np.full(t_len, 0.95, dtype=np.float32)

        fused = fuse_adaptive_head_and_gaze(
            mediapipe_head={"head_rot_cam": r_mp, "conf": c_mp, "fps": np.float32(30.0)},
            repnet360_head={"head_rot_cam": r_6d, "conf": c_6d, "fps": np.float32(30.0)},
            sam3d_head={"head_rot_cam": r_sm, "conf": c_sm, "fps": np.float32(30.0)},
            gaze_3d={"gaze_dir_cam": ug_dir, "conf": ug_conf, "model": "unigaze"},
            gazelle={"gaze_dir_2d_or_3d": gz_dir, "conf": gz_conf},
        )
        reg = fused["regime"].tolist()
        self.assertEqual(reg[2], "frontal")
        self.assertEqual(reg[15], "profile")
        self.assertEqual(reg[26], "rear")

        # MediaPipe dominates frontal weight, SAM3D dominates rear, 6DRepNet360 carries profile
        ew = fused["expert_weights"]
        self.assertGreater(float(ew[2, 0]), 0.45)
        self.assertGreater(float(ew[15, 1]), 0.55)
        self.assertGreater(float(ew[26, 2]), 0.45)

        # Gaze decouples from head: frontal uses unigaze, rear switches cleanly to gazelle
        self.assertEqual(fused["gaze_source"][2], "unigaze")
        self.assertEqual(fused["gaze_source"][26], "gazelle")
        # All fused head matrices must remain proper SO(3) with det = +1
        dets = np.linalg.det(fused["head_rot_cam"])
        np.testing.assert_allclose(dets, 1.0, atol=1e-4)

    def test_zero_pii_head_gaze_modules(self) -> None:
        from scripts.audit_pii import scan_repo
        self.assertEqual(scan_repo(ROOT), [])


if __name__ == "__main__":
    unittest.main()
