"""Controlled geometry, occlusion, material, symmetry and held-out camera tests."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qa_lib.normal_cage as normal_cage_mod
from fit_normal_cage import collect
from qa_lib.cv.normal_regions import visible_regions
from qa_lib.cv.ortho import ortho_depth
from qa_lib.normal_cage import Cage, Projection, areas, dot, unit


def grid(n=21, name="Patch", half=10., z=0., region="fabric", symmetric=False):
    y, x = np.mgrid[-half:half:complex(n), -half:half:complex(n)]
    p = np.stack((x, y, z+0*x), axis=2).reshape(-1, 3)
    i = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    q = np.column_stack((i, i+1, i+n+1, i+n))
    return dict(name=name, region=region, max_mm=1.0 if region else 0., symmetric_x=symmetric,
                pins=[], xyz_mm=p.tolist(), quads=q.tolist(),
                triangles=q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3).tolist())


def curved_symmetric_arch(nu=32, nv=17, radius=12.):
    """Closed symmetric head ring around Y; lateral/temple columns are invisible from front."""
    theta = (np.arange(nu) + .5) * (2 * np.pi / nu)
    ys = np.linspace(-8., 8., nv)
    yy, tt = np.meshgrid(ys, theta, indexing="ij")
    p = np.stack((radius * np.sin(tt), yy, radius * np.cos(tt)), axis=2).reshape(-1, 3)
    rows = np.arange(nv - 1)[:, None]
    cols = np.arange(nu)[None, :]
    nxt = (cols + 1) % nu
    q = np.stack((rows * nu + cols, rows * nu + nxt, (rows + 1) * nu + nxt, (rows + 1) * nu + cols),
                 axis=2).reshape(-1, 4)
    return dict(name="Cheeks", region="skin", max_mm=1.0, symmetric_x=True,
                pins=[], xyz_mm=p.tolist(), quads=q.tolist(),
                triangles=q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3).tolist())


def cage_of(*meshes):
    return Cage({"format": "avatar-normal-cage-v1", "meshes": list(meshes)})


def bump(cage):
    v, u = np.indices((96, 96))
    x, y = (u-48)/4, (48-v)/4
    # Known displacement: z = 0.45 * (1 - r^2 / 49)^3 inside a disk, zero outside.
    gradient = .45 * 6 / 49 * np.maximum(0, 1-(x*x+y*y)/49)**2
    ref = unit(np.stack([gradient*x, gradient*y, 1+0*x], axis=2))
    seed = Projection(cage, cage.p, cage.n, u.shape, np.eye(3), 48, 4)
    return dict(ref=ref, masks={"fabric": np.ones_like(u, dtype=bool)}, seed=seed)


class CageTests(unittest.TestCase):
    def test_known_surface_recovery(self):
        cage = cage_of(grid())
        view = bump(cage)
        offset, counts = collect(cage, {"front": view}, "right")
        target = .45 * np.maximum(0, 1 - (cage.p[:, :2]**2).sum(axis=1)/49)**3
        self.assertGreater(counts["front"], 150)
        self.assertLess(np.linalg.norm(offset[:, 2]-target), .25 * np.linalg.norm(target))
        np.testing.assert_array_equal(offset[cage.limit == 0], 0)
        np.testing.assert_array_equal(offset[:, :2], 0)
        view["ref"][:] = [0, 0, 1]
        flat, _ = collect(cage, {"front": view}, "right")
        np.testing.assert_array_equal(flat, 0)

    def test_caps_and_profile_rotation(self):
        rotation = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        mesh = grid()
        mesh["max_mm"] = .06
        mesh["xyz_mm"] = (np.asarray(mesh["xyz_mm"]) @ rotation).tolist()
        cage = cage_of(mesh)
        view = bump(cage)
        view["seed"] = Projection(cage, cage.p, cage.n, (96, 96), rotation, 48, 4)
        delta, _ = collect(cage, {"left": view}, "right")
        np.testing.assert_array_equal(delta[:, 1:], 0)
        self.assertAlmostEqual(delta[220, 0], mesh["max_mm"], places=5)
        self.assertLessEqual(np.max(np.linalg.norm(delta, axis=1)), mesh["max_mm"]+1e-9)

    def test_fold_including_a_tangent_strip_stays_fixed(self):
        mesh = grid()
        # Flatten the central column of quads in the side camera.
        p = np.asarray(mesh["xyz_mm"])
        p[:, 2] = .025 * np.maximum(0, np.abs(p[:, 0]) - 1)**2
        mesh["xyz_mm"] = p.tolist()
        cage = cage_of(mesh)
        self.assertFalse(cage.limit[np.abs(p[:, 0]) <= 2].any())
        self.assertGreater(cage.limit.max(), 0)

    def test_occluding_quad_blocks_interior_even_far_from_its_vertices(self):
        cage = cage_of(grid(), grid(2, "Bang", half=3.75, z=1.5, region=""))
        view = bump(cage)
        delta, _ = collect(cage, {"front": view}, "right")
        covered = np.max(np.abs(cage.p[:, :2]), axis=1) < 3.75
        np.testing.assert_array_equal(delta[covered], 0)
        np.testing.assert_array_equal(delta[-4:], 0)
        self.assertGreater(np.max(np.abs(delta)), .005)
        view["masks"]["fabric"][:] = False
        np.testing.assert_array_equal(collect(cage, {"front": view}, "right")[0], 0)

    def test_holdout_not_consulted_and_pins_block_mirrored_partner(self):
        mesh = grid(symmetric=True)
        mesh["pins"] = [218]
        cage = cage_of(mesh)
        front = bump(cage)
        delta, obs = collect(cage, {"front": front, "right": None}, "right")
        self.assertNotIn("right", obs)
        np.testing.assert_array_equal(delta, collect(cage, {"front": front}, "none")[0])
        self.assertGreater(delta[220, 2], .04)
        np.testing.assert_array_equal(delta[[218, 222]], 0)
        z = delta[:, 2].reshape(21, 21)
        np.testing.assert_allclose(z, z[:, ::-1], atol=1e-10)

    def test_symmetric_profile_only_vertices_deform_under_right_holdout(self):
        nu, nv = 32, 17
        cage = cage_of(curved_symmetric_arch(nu=nu, nv=nv))
        shape = (112, 112)
        mask = {"skin": np.ones(shape, dtype=bool)}
        # Columns 10..12 (+X temple, theta ~ 118..141 deg) and 19..21 (-X mirror) face away from front.
        front_seed = Projection(cage, cage.p, cage.n, shape, np.eye(3), 56, 4)
        front_ref, _ = front_seed.pixels()
        _, front_w = front_seed.observe(front_ref, mask)
        flank_cols = [10, 11, 20, 21]
        self.assertTrue((cage.limit.reshape(nv, nu)[nv // 2, flank_cols] > 0).all())
        np.testing.assert_array_equal(front_w.reshape(nv, nu)[:, flank_cols], 0)

        # Left camera (+X side) observes an outward lateral bump around z ~ -7 mm (col 10..11); right is held out.
        left_rot = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        left_seed = Projection(cage, cage.p, cage.n, shape, left_rot, 56, 4)
        v, u = np.indices(shape)
        cx, cy = (u - 82) / 4, (56 - v) / 4
        grad = .45 * 6 / 36 * np.maximum(0, 1 - (cx*cx + cy*cy) / 36)**2
        base_left, covered = left_seed.pixels()
        left_ref = unit(base_left + np.stack([grad * cx, grad * cy, 0 * cx], axis=2))
        left_ref[covered < 0] = [0, 0, 1]

        views = {
            "front": dict(ref=front_ref, masks=mask, seed=front_seed),
            "left": dict(ref=left_ref, masks=mask, seed=left_seed),
            "right": None,
        }
        delta, obs = collect(cage, views, "right")
        self.assertNotIn("right", obs)
        disp = delta.reshape(nv, nu, 3)
        # Profile-only +X lateral vertices (col 10) AND their unobserved -X mirror partners (col 21) deform symmetrically.
        self.assertGreater(np.linalg.norm(disp[nv // 2, 10]), .05)
        self.assertGreater(np.linalg.norm(disp[nv // 2, 21]), .05)
        np.testing.assert_allclose(disp[:, :, 0], -disp[:, ::-1, 0], atol=1e-9)
        np.testing.assert_allclose(disp[:, :, 1], disp[:, ::-1, 1], atol=1e-9)
        np.testing.assert_allclose(disp[:, :, 2], disp[:, ::-1, 2], atol=1e-9)

    def test_degenerate_occluder_quads_do_not_crash_cage(self):
        # Collapse a quad tip on a read-only occluder (two coincident corners -> zero-area triangle).
        occ_xyz = [[-2., -2., 2.], [2., -2., 2.], [2., 2., 2.], [-2., 2., 2.],
                   [0., 3., 2.], [0., 3., 2.]]
        occ_quads = [[0, 1, 2, 3], [3, 2, 4, 5]]
        occ_tris = [[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5]]
        occluder = dict(name="StrandTip", region="", max_mm=0., symmetric_x=False,
                        pins=[], xyz_mm=occ_xyz, quads=occ_quads, triangles=occ_tris)
        with np.errstate(divide="raise", invalid="raise"):
            cage = cage_of(grid(), occluder)
            view = bump(cage)
            delta, _ = collect(cage, {"front": view}, "right")
            normals, owners = view["seed"].pixels()
        self.assertTrue(np.isfinite(delta).all())
        self.assertTrue(np.isfinite(normals).all())
        self.assertTrue((owners >= -1).all())
        np.testing.assert_array_equal(delta[-6:], 0)
        covered = np.max(np.abs(cage.p[:-6, :2]), axis=1) < 2.0
        np.testing.assert_array_equal(delta[:-6][covered], 0)
        self.assertGreater(np.max(np.abs(delta[:-6])), .01)

        # Movable interior vertices incident to a degenerate triangle must still be rejected.
        bad_movable = grid(9, name="BadMovable")
        center = 4 * 9 + 4
        bad_movable["xyz_mm"][center + 1] = bad_movable["xyz_mm"][center]
        with self.assertRaisesRegex(ValueError, "Degenerate source triangles"):
            cage_of(bad_movable)

    def test_visible_color_competition_rejects_ambiguous_and_background(self):
        rgb = np.zeros((60, 60, 3), dtype=np.uint8)
        rgb[:, :30] = [151, 70, 90]
        rgb[:, 30:] = [20, 80, 150]
        colors = {"coat": ["#97465a"], "trim": ["#145096"], "ambiguous": ["#155097"]}
        fg = np.ones(rgb.shape[:2], dtype=bool)
        fg[:5] = False
        masks, _ = visible_regions(rgb, fg, "head_front", colors)
        self.assertTrue(masks["coat"][20, 12])
        self.assertFalse(masks["coat"][:5].any())
        self.assertFalse(masks["trim"].any() or masks["ambiguous"].any())
        # No rear landmark samples: don't propagate the right profile's colors.
        anchors = {"views": {"head_right": {"hair_samples_xy": [[.25, .5]]}}}
        rear, _ = visible_regions(rgb, fg, "head_back", {}, anchors)
        self.assertEqual(rear, {})

    def test_opaque_projection_rectangular_and_clipped(self):
        # In Y-down image pixel coordinates, +Z CCW 3D triangles have det = b_x*c_y - c_x*b_y < 0.
        tri = np.array([[[-2., -2., 1.], [0., 7., 1.], [8., 0., 1.]],
                        [[0., 0., 2.], [0., 5., 2.], [5., 0., 3.]],
                        [[1., 0., 9.], [1., 1., 9.], [1., 2., 9.]]])
        b, c = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        det = b[:, 0] * c[:, 1] - c[:, 0] * b[:, 1]
        self.assertTrue((det[:2] < 0).all())
        ids = np.empty((7, 12), dtype=int)
        depth = ortho_depth(tri, ids.shape, ids)
        self.assertAlmostEqual(depth[1, 2], 2.4)
        self.assertEqual(ids[1, 2], 1)
        self.assertEqual(ids[1, 6], 0)
        self.assertEqual(ids[5, 10], -1)
        np.testing.assert_array_equal(depth, ortho_depth(tri, ids.shape))
        # Backface culling keeps +Z CCW Y-down triangles (det < 0) and culls -Z CW backfaces (det > 0).
        cw = tri[:, ::-1]
        cw_b, cw_c = cw[:, 1] - cw[:, 0], cw[:, 2] - cw[:, 0]
        self.assertTrue((cw_b[:2, 0] * cw_c[:2, 1] - cw_c[:2, 0] * cw_b[:2, 1] > 0).all())
        self.assertTrue(np.isneginf(ortho_depth(cw, ids.shape, cull_backfaces=True)).all())
        np.testing.assert_array_equal(depth, ortho_depth(tri, ids.shape, cull_backfaces=True))

        # Also verify on a closed 3D ring projected through Y-down screen coordinates.
        arch = cage_of(curved_symmetric_arch(nu=16, nv=5))
        proj = Projection(arch, arch.p, arch.n, (96, 96), np.eye(3), 48, 3)
        screen_tris = proj.screen[arch.tri]
        tri_n3d = areas(arch.p, arch.tri)
        front_mask = tri_n3d[:, 2] > 1e-6
        back_mask = tri_n3d[:, 2] < -1e-6
        culled_back = ortho_depth(screen_tris[back_mask], (96, 96), cull_backfaces=True)
        kept_front = ortho_depth(screen_tris[front_mask], (96, 96), cull_backfaces=True)
        self.assertTrue(np.isneginf(culled_back).all())
        self.assertTrue(np.isfinite(kept_front).any())
        np.testing.assert_array_equal(
            kept_front, ortho_depth(screen_tris, (96, 96), cull_backfaces=True)
        )

    def test_single_free_variable_solve_and_spsolve_scalar_fallback(self):
        # A 5x5 open grid freezes the boundary and first interior ring, leaving m == 1 free vertex (index 12).
        mesh = grid(n=5, half=4.0)
        # Offset vertex 12 slightly in +X so a lateral normal observation has non-zero divergence at m == 1.
        mesh["xyz_mm"][12][0] = 0.9
        cage = cage_of(mesh)
        self.assertEqual(int(np.count_nonzero(cage.limit > 0)), 1)
        self.assertGreater(cage.limit[12], 0)

        votes = np.zeros_like(cage.p)
        weight = np.zeros(len(cage.p))
        votes[12] = unit(np.array([-0.55, 0.0, 1.0]))
        weight[12] = 1.0

        delta = cage.solve(votes, weight)
        self.assertEqual(delta.shape, cage.p.shape)
        self.assertGreater(delta[12, 2], 0.05)
        np.testing.assert_array_equal(delta[np.arange(len(delta)) != 12], 0)

        # Trigger L-BFGS-B cap path with m == 1 AND 0-D spsolve return (SciPy < 1.14 behavior).
        tight = grid(n=5, half=4.0)
        tight["xyz_mm"][12][0] = 0.9
        tight["max_mm"] = 0.02
        tight_cage = cage_of(tight)
        real_spsolve = normal_cage_mod.spsolve
        with mock.patch.object(normal_cage_mod, "cg", return_value=(np.array([np.nan]), 1)), \
             mock.patch.object(normal_cage_mod, "spsolve",
                               side_effect=lambda a, b: np.float64(np.asarray(real_spsolve(a, b)).ravel()[0])):
            capped = tight_cage.solve(votes, weight)
        self.assertAlmostEqual(float(capped[12, 2]), 0.02, places=6)

        # Non-finite spsolve output must raise ValueError("Non-finite fit") immediately before L-BFGS-B.
        with mock.patch.object(normal_cage_mod, "cg", return_value=(np.array([np.nan]), 1)), \
             mock.patch.object(normal_cage_mod, "spsolve", return_value=np.float64(np.nan)):
            with self.assertRaisesRegex(ValueError, "Non-finite fit"):
                tight_cage.solve(votes, weight)

    def test_pinned_degenerate_triangle_on_editable_mesh_python_and_cpp_parity(self):
        # Editable 7x7 grid with an attached pinned degenerate pole/tip quad (two distinct indices at same XYZ).
        mesh = grid(n=7, name="EditableTip", half=6.0, region="fabric")
        p = list(mesh["xyz_mm"])
        tip_a, tip_b = len(p), len(p) + 1
        p.extend([[0.0, 8.0, 0.0], [0.0, 8.0, 0.0]])
        mesh["xyz_mm"] = p
        # Top row of 7x7 grid has indices 42..48; attach quad [44, 45, tip_a, tip_b] and pin its 4 corners.
        mesh["quads"].append([44, 45, tip_a, tip_b])
        mesh["triangles"].extend([[44, 45, tip_a], [44, tip_a, tip_b]])
        mesh["pins"] = [44, 45, tip_a, tip_b]

        cage = cage_of(mesh)
        # Verify the degenerate triangle [44, tip_a, tip_b] exists on the editable mesh and is pinned.
        tri_areas = dot(cage.area, cage.area)
        self.assertTrue((tri_areas <= 1e-18).any())
        view = bump(cage)
        delta, _ = collect(cage, {"front": view}, "right")
        self.assertGreater(float(np.max(np.linalg.norm(delta, axis=1))), 0.02)
        np.testing.assert_array_equal(delta[[44, 45, tip_a, tip_b]], 0)

        # Verify Python backoff also catches a flipped shorter diagonal that creates an inverted alternate triangle.
        reflex = grid(n=5, name="ReflexCenter", half=4.0, region="fabric")
        rp = np.asarray(reflex["xyz_mm"], dtype=float)
        # Make quad [12, 13, 18, 17] nearly diagonal-tied in XY so lifting vertex 12 in -X/+Z flips |b'-d'| < |c'-a'|
        # into a concave dart where BD triangle [13, 18, 17] inverts against quad_n.
        rp[18, :2] = [0.25, 0.25]
        rp[13, :2] = [2.2, -0.1]
        rp[17, :2] = [-0.1, 2.2]
        reflex["xyz_mm"] = rp.tolist()
        reflex_cage = cage_of(reflex)
        rvotes = np.zeros_like(reflex_cage.p)
        rweight = np.zeros(len(reflex_cage.p))
        rvotes[12] = unit(np.array([0.5, 0.5, 1.0]))
        rweight[12] = 1.0
        rdelta = reflex_cage.solve(rvotes, rweight)
        self.assertTrue(np.isfinite(rdelta).all())

        # Compile and run C++ avatar::normal_fit::writeCage + avatar::normal_fit::apply if a C++17 toolchain exists.
        cxx_cmd = None
        cxx_env = None
        if os.name == "nt":
            cl = shutil.which("cl")
            if cl and os.getenv("INCLUDE"):
                cxx_cmd = ("msvc_direct", cl)
            else:
                vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
                    r"Microsoft Visual Studio\Installer\vswhere.exe"
                )
                if vswhere.is_file():
                    out = subprocess.run(
                        [str(vswhere), "-latest", "-products", "*",
                         "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                         "-property", "installationPath"],
                        capture_output=True, text=True, timeout=30
                    )
                    vcvars = Path(out.stdout.strip()) / r"VC\Auxiliary\Build\vcvars64.bat"
                    if out.returncode == 0 and out.stdout.strip() and vcvars.is_file():
                        cxx_cmd = ("msvc_vcvars", str(vcvars))
        elif shutil.which(os.getenv("CXX", "c++")):
            cxx_cmd = ("posix", shutil.which(os.getenv("CXX", "c++")))

        if cxx_cmd is not None:
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                cpp = work / "fit_parity.cpp"
                exe = work / ("fit_parity.exe" if os.name == "nt" else "fit_parity")
                engine_inc = ROOT / "assets/engine"
                cpp.write_text(
                    '#include "normal_fit.hpp"\n'
                    '#include <fstream>\n'
                    'int main(int argc, char** argv) {\n'
                    '    if (argc != 3) return 2;\n'
                    '    avatar::Mesh m{"EditableTip"};\n'
                    '    const int n = 7;\n'
                    '    for (int r = 0; r < n; ++r)\n'
                    '        for (int c = 0; c < n; ++c)\n'
                    '            m.add({-6.0 + 2.0 * c, -6.0 + 2.0 * r, 0.0});\n'
                    '    for (int r = 0; r < n - 1; ++r)\n'
                    '        for (int c = 0; c < n - 1; ++c) {\n'
                    '            int i = r * n + c;\n'
                    '            m.quad(i, i + 1, i + n + 1, i + n);\n'
                    '        }\n'
                    '    int tipA = m.add({0.0, 8.0, 0.0});\n'
                    '    int tipB = m.add({0.0, 8.0, 0.0});\n'
                    '    m.quad(44, 45, tipA, tipB);\n'
                    '    avatar::normal_fit::Part part{m, "fabric", 1.0, {44, 45, tipA, tipB}, false};\n'
                    '    std::string mode = argv[1];\n'
                    '    if (mode == "write") {\n'
                    '        avatar::normal_fit::writeCage(argv[2], {part});\n'
                    '        return 0;\n'
                    '    }\n'
                    '    avatar::normal_fit::apply(argv[2], {part});\n'
                    '    return m.p[24].z > 0.01 ? 0 : 3;\n'
                    '}\n',
                    encoding="utf-8",
                )
                kind, tool = cxx_cmd
                if kind == "msvc_direct":
                    comp = subprocess.run(
                        [tool, "/nologo", "/utf-8", "/EHsc", "/std:c++17", "/W4", "/WX",
                         f"/I{engine_inc}", str(cpp), f"/Fe:{exe}"],
                        cwd=work, capture_output=True, text=True, env=cxx_env, timeout=120
                    )
                elif kind == "msvc_vcvars":
                    bat = work / "build.cmd"
                    bat.write_text(
                        f'@call "{tool}" >nul\r\n'
                        f'@if errorlevel 1 exit /b 1\r\n'
                        f'cl /nologo /utf-8 /EHsc /std:c++17 /W4 /WX /I"{engine_inc}" "{cpp}" /Fe:"{exe}"\r\n',
                        encoding="utf-8",
                    )
                    comp = subprocess.run(["cmd", "/c", str(bat)], cwd=work, capture_output=True, text=True, timeout=120)
                else:
                    comp = subprocess.run(
                        [tool, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                         "-I", str(engine_inc), str(cpp), "-o", str(exe)],
                        cwd=work, capture_output=True, text=True, timeout=120
                    )
                self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)

                cage_json = work / "cage.json"
                r1 = subprocess.run([str(exe), "write", str(cage_json)], cwd=work, capture_output=True, text=True, timeout=30)
                self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)

                snapshot = cage_json.read_text(encoding="utf-8")
                cpp_cage = Cage(json.loads(snapshot))
                cpp_delta, _ = collect(cpp_cage, {"front": bump(cpp_cage)}, "right")
                ids = np.flatnonzero(np.linalg.norm(cpp_delta, axis=1) > 1e-9)
                self.assertGreater(len(ids), 0)
                patch_json = work / "patch.json"
                patch_json.write_text(json.dumps({
                    "status": "REVIEW",
                    "cage": snapshot,
                    "offsets_mm": {"EditableTip": [[int(i), *cpp_delta[i].tolist()] for i in ids]},
                }), encoding="utf-8")
                r2 = subprocess.run([str(exe), "apply", str(patch_json)], cwd=work, capture_output=True, text=True, timeout=30)
                self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)

    def test_reject_out_of_range_and_duplicate_mesh(self):
        mesh = grid()
        with self.assertRaises(ValueError):
            cage_of(mesh, mesh)
        mesh["pins"] = [-1]
        with self.assertRaises(ValueError):
            cage_of(mesh)


if __name__ == "__main__":
    unittest.main()
