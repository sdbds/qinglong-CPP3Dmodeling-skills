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
                       "head_top_px": 8, "head_chin_px": 72}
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

    def test_multilayer_quad_interior_occlusion(self):
        # Front quad spans [0..6]x[0..6] at z = 1.5; inner quad sits at z = 0.0 (1.5 steps behind).
        uv = np.array([[0., 0.], [6., 0.], [6., 6.], [0., 6.],
                       [2., 2.], [4., 2.], [4., 4.], [2., 4.]])
        depth = np.array([1.5, 1.5, 1.5, 1.5, 0., 0., 0., 0.])
        faces = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
        seen = draft.visibility(uv, depth, faces)
        self.assertEqual(seen.tolist(), [True, True, True, True, False, False, False, False])

    def test_geometry_above_head_top_px_is_preserved(self):
        # Skull crown is at y=28 (Y = 1.60 m), while hair/hat extends up to y=4 (0 <= y < head_top_px).
        config = {"standing_height_m": 1.6, "head_height_crown_to_chin_m": .24,
                  "head_top_px": 28, "head_chin_px": 76}
        y, x = np.indices((96, 96))
        u, v = (x - 48) / 26, (40 - y) / 36
        m = u*u + v*v < 1
        maps = {side: np.stack((u, v, np.sqrt(np.maximum(0, 1 - u*u - v*v))), axis=2) * m[:, :, None]
                for side in draft.CAMERAS}
        self.assertTrue(maps["front"][6, 48].any())
        seed, fitted, _, _ = draft.build_part(maps, "head", config, 44)
        # Rows above y=28 must map above Y = 1.60 m rather than being clipped at crown height.
        self.assertGreater(seed[:, 1].max(), 1.68)
        self.assertGreater(fitted[:, 1].max(), 1.68)
        # Head-only config without standing_height_m also succeeds.
        head_only = {"head_height_crown_to_chin_m": .24, "head_top_px": 28, "head_chin_px": 76}
        seed2, fitted2, _, _ = draft.build_part(maps, "head", head_only, 36)
        self.assertTrue(np.isfinite(fitted2).all())
        self.assertGreater(seed2[:, 1].max(), 1.58)

    def test_empty_silhouette_raises_value_error(self):
        empty = np.zeros((16, 16), dtype=bool)
        filled = np.ones((16, 16), dtype=bool)
        with self.assertRaisesRegex(ValueError, "Empty silhouette support"):
            draft.sections(empty, filled)
        with self.assertRaisesRegex(ValueError, "Empty silhouette support"):
            draft.sections(filled, empty)
        self.maps["front"][:] = 0
        with self.assertRaises(ValueError):
            draft.build_part(self.maps, "head", self.config, 36)

    def test_large_uncropped_canvas_vertical_bounds_and_null_layers(self):
        # Head occupies rows 20..76 on a tall 1600x96 uncropped canvas, with "layers": null.
        tall_maps = {}
        for side, src in self.maps.items():
            canvas = np.zeros((1600, 96, 3), dtype=src.dtype)
            canvas[12:108] = src
            tall_maps[side] = canvas
        cfg = {"standing_height_m": 1.6, "head_height_crown_to_chin_m": .24,
               "head_top_px": 20, "head_chin_px": 84, "layers": None}
        seed, fitted, groups, _ = draft.build_part(tall_maps, "head", cfg, 48)
        self.assertEqual(groups[0][0], "Head")
        self.assertTrue(np.isfinite(seed).all() and np.isfinite(fitted).all())
        self.assertGreater(seed[:, 1].min(), 1.25)


if __name__ == "__main__":
    unittest.main()
