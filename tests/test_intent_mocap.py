"""Tests for continuous solo-actor bbox tracker, expression/gaze intent, schema, CLI & zero-PII hygiene."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from intent_mocap.expression_intent import (
    ARKIT_BLENDSHAPES,
    classify_facing_and_camera_intent,
    compute_eye_gaze_from_blendshapes,
    detect_intent_beats,
    smooth_and_calibrate_blendshapes,
)
from intent_mocap.schema import validate_bundle
from intent_mocap.solo_bbox import track_solo_actor_bboxes


class TestIntentMocap(unittest.TestCase):
    def test_solo_bbox_bridges_dropout_and_rejects_teleport_distractor(self) -> None:
        raw_cands = [
            [(100, 100, 260, 500, 0.92)],
            [(108, 102, 268, 502, 0.90), (880, 120, 1000, 480, 0.45)],  # distractor far away
            [],  # dropout
            [],  # dropout
            [(120, 105, 280, 505, 0.88)],
        ]
        bbox, scores, valid = track_solo_actor_bboxes(raw_cands, 1280, 720)
        self.assertEqual(bbox.shape, (5, 4))
        self.assertTrue(valid[0] and valid[1] and valid[4])
        self.assertFalse(valid[2] or valid[3])
        self.assertAlmostEqual(float(bbox[1, 0]), 108.0, delta=1.0)
        # Smooth linear interpolation across frames 2..3
        self.assertTrue(108.0 < float(bbox[2, 0]) < float(bbox[3, 0]) < 120.0)
        self.assertEqual(float(scores[2]), 0.0)

    def test_expression_smoothing_preserves_blink_and_subtracts_resting_bias(self) -> None:
        t_len = 60
        names = list(ARKIT_BLENDSHAPES)
        bs = np.zeros((t_len, len(names)), dtype=np.float32)
        idx = {n: i for i, n in enumerate(names)}
        bs[:, idx["browDownLeft"]] = 0.25  # resting frown bias
        bs[20:40, idx["mouthSmileLeft"]] = 0.80
        bs[10:13, idx["eyeBlinkLeft"]] = 0.95
        conf = np.ones(t_len, dtype=np.float32)
        out = smooth_and_calibrate_blendshapes(bs, names, conf, subtract_baseline_pct=15.0)
        self.assertLess(float(np.median(out[:, idx["browDownLeft"]])), 0.05)
        self.assertGreater(float(np.max(out[10:13, idx["eyeBlinkLeft"]])), 0.65)
        self.assertGreater(float(np.mean(out[24:36, idx["mouthSmileLeft"]])), 0.70)

    def test_eye_gaze_compensates_turned_head_for_camera_intent(self) -> None:
        t_len = 20
        names = list(ARKIT_BLENDSHAPES)
        idx = {n: i for i, n in enumerate(names)}
        bs = np.zeros((t_len, len(names)), dtype=np.float32)
        # Head yawed +18 deg toward viewer-right (+X); eyes glance back viewer-left (-X)
        bs[:, idx["eyeLookInLeft"]] = 0.65
        bs[:, idx["eyeLookOutRight"]] = 0.65
        gaze = compute_eye_gaze_from_blendshapes(bs, names)
        self.assertLess(float(np.mean(gaze["eye_yaw_deg"])), -15.0)

        ang = np.radians(18.0)
        r_yaw = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
        heads = np.repeat(r_yaw[None], t_len, axis=0)
        conf = np.ones(t_len, dtype=np.float32)

        without_eyes = classify_facing_and_camera_intent(heads, conf)
        with_eyes = classify_facing_and_camera_intent(heads, conf, eye_yaw_deg=gaze["eye_yaw_deg"], eye_pitch_deg=gaze["eye_pitch_deg"])
        self.assertGreater(float(np.mean(with_eyes["looking_at_camera"])), float(np.mean(without_eyes["looking_at_camera"])))
        self.assertEqual(without_eyes["facing_labels"][0], "facing_viewer_right")

    def test_intent_beats_detect_wave_cheek_chin_smile(self) -> None:
        t_len, fps = 90, 30.0
        fbox = np.tile(np.array([200.0, 100.0, 300.0, 220.0], dtype=np.float32), (t_len, 1))  # cx=250, cy=160, h=120
        heads = np.repeat(np.eye(3, dtype=np.float32)[None], t_len, axis=0)
        conf = np.ones(t_len, dtype=np.float32)

        kp_l = np.full((t_len, 21, 2), np.nan, dtype=np.float32)
        kp_r = np.full((t_len, 21, 2), np.nan, dtype=np.float32)
        cf_l = np.zeros(t_len, dtype=np.float32)
        cf_r = np.zeros(t_len, dtype=np.float32)
        # Frames 5..25: upright Left wave at x = cx + 1.0*fh = 370, wrist y = cy + 0.4*fh = 208, index tip y = 130
        kp_l[5:25, 0] = [370.0, 208.0]
        kp_l[5:25, 8] = [370.0, 130.0]
        kp_l[5:25, 12] = [370.0, 125.0]
        cf_l[5:25] = 0.90
        # Frames 35..50: Right hand fingertips touching left cheek
        kp_r[35:50, 0] = [205.0, 210.0]
        kp_r[35:50, 8] = [200.0, 162.0]
        kp_r[35:50, 12] = [202.0, 164.0]
        cf_r[35:50] = 0.85
        # Frames 60..72: both hands under chin
        kp_l[60:72, 0] = [265.0, 275.0]
        kp_r[60:72, 0] = [235.0, 275.0]
        cf_l[60:72] = 0.90
        cf_r[60:72] = 0.90

        names = list(ARKIT_BLENDSHAPES)
        bs = np.zeros((t_len, len(names)), dtype=np.float32)
        bs[10:25, names.index("mouthSmileLeft")] = 0.70
        bs[10:25, names.index("mouthSmileRight")] = 0.70

        summary = detect_intent_beats(
            fps=fps,
            head_pose={"head_rot_cam": heads, "face_bbox": fbox, "conf": conf},
            face_expressions={"blendshape_names": names, "blendshapes": bs, "conf": conf},
            wilor_hands={"keypoints_2d_L": kp_l, "keypoints_2d_R": kp_r, "conf_L": cf_l, "conf_R": cf_r},
        )
        kinds = {b["kind"] for b in summary["beats"]}
        self.assertIn("wave", kinds)
        self.assertIn("hand_on_face", kinds)
        self.assertIn("hands_under_chin", kinds)
        self.assertIn("smile", kinds)

    def test_cli_demo_synthetic_and_schema_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [sys.executable, "-m", "intent_mocap", "demo-synthetic", "--output-dir", td],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["validation"]["ok"])
            self.assertGreaterEqual(len(payload["beats"]), 3)
            self.assertTrue(validate_bundle(Path(td))["ok"])

    def test_zero_pii_in_repo(self) -> None:
        from scripts.audit_pii import scan_repo
        self.assertEqual(scan_repo(ROOT), [])


if __name__ == "__main__":
    unittest.main()
