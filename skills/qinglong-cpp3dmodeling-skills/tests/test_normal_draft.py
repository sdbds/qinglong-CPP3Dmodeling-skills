"""Registered silhouettes stay fixed while only the normal observations change."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_normal_draft as draft


class NormalDraftTests(unittest.TestCase):
    def setUp(self):
        self.config = {"standing_height_m": 1.6, "head_height_crown_to_chin_m": .24,
                       "head_top_px": 8, "head_chin_px": 72, "body_top_px": 8, "body_sole_px": 88}
        y, x = np.indices((96, 96))
        u, v = (x - 48) / 30, (40 - y) / 32
        m = u*u + v*v < 1
        self.maps = {side: np.stack((u, v, np.sqrt(np.maximum(0, 1-u*u-v*v))), axis=2) * m[:, :, None]
                     for side in draft.CAMERAS}

    def test_camera_changes_geometry_only_on_visible_surface(self):
        seed, shape, groups, stats = draft.build_part(self.maps, "head", self.config, 40)
        self.assertTrue(all(stats["observations"].values()))
        front = self.maps["front"]
        valid = front[:, :, 2] > .8
        front[valid] = [.6, 0, .8]
        other, fitted, _, _ = draft.build_part(self.maps, "head", self.config, 40)
        np.testing.assert_array_equal(other, seed)
        shift = np.linalg.norm(shape - fitted, axis=1)
        self.assertGreater(shift[seed[:, 2] > .07].mean(), .001)
        self.assertLess(shift[seed[:, 2] < -.07].mean(), .0005)
        self.assertEqual(groups[0][2].shape[1], 4)
        normals = draft.vertex_normals(seed, groups[0][2])
        self.assertGreater(normals[seed[:, 2] > .08, 2].mean(), .6)

    def test_layer_contours_and_registration(self):
        box = [[22, 13], [74, 13], [74, 69], [22, 69]]
        self.config["layers"] = {"head": [{"name": "Head", "front": box, "left": box}]}
        seed, fitted, groups, _ = draft.build_part(self.maps, "head", self.config, 36)
        self.assertEqual(groups[0][0], "Head")
        self.assertEqual(seed.shape, fitted.shape)
        self.assertTrue(np.isfinite(fitted).all())
        self.maps["left"] = self.maps["left"][:-1]
        with self.assertRaisesRegex(ValueError, "registered"):
            draft.build_part(self.maps, "head", self.config, 36)

    def test_hidden_surface_has_no_front_observation(self):
        projected = np.array([[4, 3], [4, 3], [17, 8]])
        seen = draft.visibility(projected, np.array([12., -8., 7.]))
        self.assertEqual(seen.tolist(), [True, False, True])


if __name__ == "__main__":
    unittest.main()
