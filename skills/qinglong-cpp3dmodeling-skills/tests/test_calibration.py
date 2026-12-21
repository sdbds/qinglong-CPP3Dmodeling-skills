"""Regression coverage for measurements, not changes to the pass thresholds."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from qa_lib.topology import gates
from qa_lib.cv.face_align import crown_chin_align_front
from qa_lib.cv.face_anchors import load_head_calibration
from qa_lib.cv.silhouette_core import compare_pair


class PortraitCalibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name in ("views", "renders", "config"):
            (root / name).mkdir()
        self.ref = root / "views/head_front.png"
        self.ren = root / "renders/head_front.png"
        self.anchors = root / "config/face_anchors.json"
        self.report = root / "renders/verify_report.json"
        self.anchors.write_text(json.dumps({"views": {"head_front": {
            "crown_xy": [0.5, 0.1], "chin_xy": [0.5, 0.5]
        }}}), encoding="utf-8")

    def portrait(self, file, width=40, tail=90, scale=1, dx=0):
        img = Image.new("RGB", (250 * scale, 250 * scale), "white")
        draw = ImageDraw.Draw(img)
        for start, end, half in ((25, 125, 40), (125, 125 + tail, width)):
            draw.rectangle(((125 + dx - half) * scale, start * scale,
                            (125 + dx + half) * scale - 1, end * scale - 1), fill="#423934")
        img.save(file)

    def camera(self, dx=0, mask=None):
        frame = {"spanMm": 250, "chinX": (125 + dx) / 250, "chinY": 0.5,
                 "sha256": hashlib.sha256(self.ren.read_bytes()).hexdigest()}
        if mask:
            frame["maskSha256"] = hashlib.sha256(mask.read_bytes()).hexdigest()
        self.report.write_text(json.dumps({"headCalibration": {"head_front": frame, "head_back": frame}}))

    def test_hair_does_not_set_head_scale_or_land_in_jaw_band(self):
        self.portrait(self.ref)
        self.portrait(self.ren, width=55, scale=2, dx=12)
        self.camera(dx=12)
        result = compare_pair(self.ref, self.ren, "head", 100, "head_front")
        bands = {b["band"]: b for b in result["bands"]}
        self.assertLess(bands["Jaw_Chin"]["p95_mm"], 1)
        self.assertAlmostEqual(bands["Neck_LowerHair"]["p95_mm"], 15, delta=1)
        scale = result["calibration"]
        self.assertAlmostEqual((scale["chin_row"] - scale["crown_row"]) * scale["mm_per_px"], 100, delta=0.5)

    def test_hair_length_difference_is_not_rescaled_away(self):
        self.portrait(self.ref)
        self.portrait(self.ren, tail=45)
        self.camera()
        result = compare_pair(self.ref, self.ren, "head", 100, "head_front")
        self.assertLess(result["iou"], 0.85)
        self.assertLess(result["bands"][3]["p95_mm"], 1)

    def test_short_portraits_keep_original_registration(self):
        self.portrait(self.ref, tail=8)
        self.portrait(self.ren, tail=8)
        legacy = compare_pair(self.ref, self.ren, "head", 100, "head_front")
        self.camera()
        self.assertEqual(compare_pair(self.ref, self.ren, "head", 100, "head_front"), legacy)

    def test_stale_camera_or_mask_cannot_override_alignment(self):
        self.portrait(self.ref)
        self.portrait(self.ren)
        mask = self.ren.with_name("skin.png")
        self.portrait(mask)
        self.camera(mask=mask)
        self.assertEqual(load_head_calibration(self.ren, "head_front", mask), (0.5, 0.5, 250))
        self.portrait(mask, tail=60)
        self.assertIsNone(load_head_calibration(self.ren, "head_front", mask))
        self.portrait(self.ren, scale=2)
        self.assertNotIn("calibration", compare_pair(self.ref, self.ren, "head", 100, "head_front"))

    def test_render_chin_uses_projection_not_bottom_green_row(self):
        rgb = np.full((250, 250, 3), 180, dtype=np.float32)
        ids = np.zeros_like(rgb)
        ids[25:125, 85:165, 1] = 255
        ids[125:135, 115:135, 1] = 255
        fg = ids[:, :, 1] > 0
        ref = crown_chin_align_front(rgb, fg, mask_raw=ids)
        render = crown_chin_align_front(rgb, fg, mask_raw=ids, ref_d=ref, calibration=(0.5, 0.5, 250))
        self.assertGreater(ref["_raw_pack"]["chin_raw"], 130)
        self.assertEqual(render["_raw_pack"]["chin_raw"], 124.5)

    def test_back_uses_registered_front_scale_only_for_matching_crops(self):
        self.portrait(self.ref)
        back = self.ref.with_name("head_back.png")
        self.portrait(back)
        self.portrait(self.ren)
        self.camera()
        self.assertIn("calibration", compare_pair(back, self.ren, "head", 100, "head_back"))
        self.portrait(self.ref, tail=8)
        self.assertNotIn("calibration", compare_pair(back, self.ren, "head", 100, "head_back"))
        self.portrait(self.ref, scale=2)
        self.assertNotIn("calibration", compare_pair(back, self.ren, "head", 100, "head_back"))


class JointLandmarks(unittest.TestCase):
    def setUp(self):
        self.nodes = [{"mesh": 0, "skin": 0}, {"name": "leftUpperArm"},
                      {"name": "leftLowerArm"}, {"name": "leftHand"}, {"name": "leftHand"}]
        self.gltf = {"nodes": self.nodes, "skins": [{"joints": [1, 2, 3]}]}
        self.mats = [np.eye(4) for _ in self.nodes]
        for i, mat in enumerate(self.mats):
            mat[0, 3] = i * 0.2

    def test_glb_uses_its_skin_not_an_unrelated_named_node(self):
        points = gates._skin_joint_positions(self.gltf, 0, self.mats)
        np.testing.assert_allclose(points["leftLowerArm"], [0.4, 0, 0])
        np.testing.assert_allclose(points["leftHand"], [0.6, 0, 0])
        self.assertEqual(gates._skin_joint_positions(self.gltf, 1, self.mats), {})

    def test_unreliable_skin_does_not_override_geometric_fallback(self):
        for joints in ([1, 2], [1, 2, 3, 4], [1, 2, 999], []):
            with self.subTest(joints=joints):
                self.gltf["skins"][0]["joints"] = joints
                self.assertEqual(gates._skin_joint_positions(self.gltf, 0, self.mats), {})
        self.gltf["skins"][0]["joints"] = [1, 2, 3]
        self.mats[3] = self.mats[2].copy()
        self.assertEqual(gates._skin_joint_positions(self.gltf, 0, self.mats), {})

    def test_vrm_mapping_remains_authoritative(self):
        self.gltf["extensions"] = {"VRMC_vrm": {"humanoid": {"humanBones": {"leftHand": {"node": 4}}}}}
        pos = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0]], dtype=float)
        ctx = {"_model_sig": (id(self.gltf), 0), "world_mats": self.mats, "world_prims": [
            {"mi": 0, "mname": "Body", "mat_name": "Body", "pos": pos, "idx": np.array([[0, 1, 2]])}]}
        with patch.object(gates, "analyze_body_topology", return_value={}) as analyze:
            gates.inspect_topology("test.vrm", self.gltf, b"", ctx)
            np.testing.assert_allclose(analyze.call_args.args[2]["leftHand"], [0.8, 0, 0])
