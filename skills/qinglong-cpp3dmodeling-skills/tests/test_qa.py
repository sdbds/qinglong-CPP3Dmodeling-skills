"""Run from the skill root: python -B -m unittest discover -s tests -v"""

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS = TESTS_DIR.parent / "scripts"
for _p in (str(TESTS_DIR), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qa_lib.cv.silhouette_core import _long_portrait
from qa_lib.gltf_io import extract_primitive_triangles
from qa_lib.mesh_roles import (
    REQUIRED_26_EA_MORPHS, REQUIRED_54_HUMANOID_BONES,
    REQUIRED_CUSTOM_EXPRESSIONS, REQUIRED_PRESET_EXPRESSIONS,
)
from qa_lib.textures.uv_ops import load_glb_image_rgba
from qa_lib.reports import diagnostic, report_outputs, report_path
from run_cpu import check_reports as check_cpu_reports


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, script, *args):
        return subprocess.run(
            [sys.executable, "-B", SCRIPTS / script, *args], cwd=self.root,
            capture_output=True, encoding="utf-8", errors="replace", timeout=120,
        )


class ReportPathTests(CliTest):
    def test_workspace_relative_and_external_paths(self):
        local = Path.cwd() / "build" / "qa" / "report.json"
        self.assertEqual(report_path(local), "build/qa/report.json")
        outside = Path.cwd().parent / "private" / "external image.png"
        self.assertEqual(report_path(outside), outside.name)
        self.assertEqual(diagnostic(ValueError(f"bad file '{outside}'")), "bad file 'external image.png'")

    def test_missing_model_does_not_publish_host_directory(self):
        model = self.root / "missing.vrm"
        out = self.root / "audit.json"
        result = self.cli("audit_avatar.py", model, "--json", out)
        self.assertEqual(result.returncode, 2)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "ERROR")
        for message in (result.stderr, *report["failures"]):
            self.assertIn(model.name, message)
            self.assertNotIn(str(self.root), message)
            self.assertNotIn(self.root.as_posix(), message)


class ReferenceNormalsTests(CliTest):
    def setUp(self):
        super().setUp()
        self.out = self.root / "build/qa/stage2_5"
        self.maps = self.root / "input/camera_normals"
        self.maps.mkdir(parents=True)
        (self.root / "views").mkdir()
        self.source = self.root / "input/concept.png"
        self.files = {"source": self.source}
        for side in ("front", "left", "right", "back"):
            name = f"head_{side}"
            self.files[name] = self.root / f"views/{name}.png"
        for name, path in self.files.items():
            image = Image.new("RGBA", (96, 64) if name == "source" else (64, 64))
            ImageDraw.Draw(image).rectangle((12, 8, 51, 55), fill="red")
            image.save(path)
            normals = Image.new("RGB", image.size, (51, 128, 230))
            ImageDraw.Draw(normals).rectangle((32, 0, 62, 60), fill=(204, 128, 230))
            normals.save(self.maps / f"{name}.png")

    def tool(self, *args, expect=0):
        result = self.cli("prepare_reference_normals.py", "--source", self.source, *args)
        self.assertEqual(result.returncode, expect, result.stdout + result.stderr)
        return json.loads((self.out / "normal_report.json").read_text(encoding="utf-8"))

    def test_original_and_all_approved_views_stay_registered(self):
        before = {name: path.read_bytes() for name, path in self.files.items()}
        report = self.tool("--normals-dir", self.maps)
        self.assertEqual(report["status"], "REVIEW")
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertTrue((self.out / "normal_review.png").is_file())
        for name, path in self.files.items():
            self.assertEqual(before[name], path.read_bytes())
            with Image.open(path) as source, Image.open(self.out / f"normals/{name}.png") as normal:
                self.assertEqual(normal.size, source.size)
                self.assertEqual(normal.getpixel((0, 0)), (0, 0, 0))
                self.assertLess(normal.getpixel((20, 30))[0], 128)
                self.assertGreater(normal.getpixel((40, 30))[0], 128)
                xyz = np.asarray(normal, dtype=np.float32)[20:40, 15:45] / 127.5 - 1
                np.testing.assert_allclose(np.linalg.norm(xyz, axis=2), 1, atol=.007)
        self.tool("--check")
        (self.out / "normals/head_left.png").write_bytes(b"stale")
        self.tool("--check", expect=2)
        self.tool("--normals-dir", self.maps)
        self.files["head_right"].write_bytes(b"changed")
        self.tool("--check", expect=2)

    def test_cage_patch_tracks_reference_registration_and_output(self):
        from test_normal_cage import grid
        self.tool("--normals-dir", self.maps)
        mesh = grid(n=13, region="hat")
        for p in mesh["xyz_mm"]:
            p[1] += 72
        cage = self.root / "build/head_cage.json"
        cage.write_text(json.dumps({"format": "avatar-normal-cage-v1", "meshes": [mesh]}))
        config = self.root / "config/normal_draft.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"standing_height_m": .096, "head_height_crown_to_chin_m": .048,
                                      "head_top_px": 8, "head_chin_px": 56,
                                      "regions": {"head": {"hat": ["#ff0000"]}}}))
        out = self.root / "build/normal_fit/head"
        def fit(*args, expect=0):
            result = self.cli("fit_normal_cage.py", "--part", "head", "--source", self.source, *args)
            self.assertEqual(result.returncode, expect, result.stdout + result.stderr)
            return json.loads((out/"fit_report.json").read_text(encoding="utf-8"))
        report = fit()
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["views"]["right"]["role"], "holdout")
        self.assertNotIn("right", report["training_vertices"])
        self.assertGreater(report["meshes"]["Patch"]["moved"], 0)
        self.assertTrue((out / "review.png").is_file())
        patch_file = out / "patch.json"
        patch = patch_file.read_bytes()
        self.assertEqual(json.loads(patch)["cage"], cage.read_text())
        self.assertEqual(fit("--check"), report)
        fit("--job", "../other", expect=2)
        fit("--job", "hair", "--holdout", "back")
        alternate = json.loads((out / "hair/fit_report.json").read_text())
        self.assertEqual(alternate["views"]["back"]["role"], "holdout")
        self.assertEqual(patch_file.read_bytes(), patch)
        self.assertEqual(fit("--check"), report)
        patch_file.write_bytes(patch + b" ")
        fit("--check", expect=2)
        patch_file.write_bytes(patch)
        config.write_text(config.read_text()+" ")
        fit("--check", expect=2)
        self.files["head_right"].write_bytes(b"stale")
        self.assertEqual(fit(expect=2)["status"], "ERROR")
        self.assertEqual(json.loads(patch_file.read_bytes())["status"], "INVALID")

    def test_bad_maps_and_incomplete_turnarounds_are_not_priors(self):
        self.tool("--normals-dir", self.maps)
        for bad in (Image.new("L", (64, 64)), Image.new("RGB", (32, 64)),
                    Image.new("RGB", (64, 64), "red"),
                    Image.new("RGB", (64, 64), (128, 128, 255))):
            bad.save(self.maps / "head_back.png")
            report = self.tool("--normals-dir", self.maps, expect=2)
            self.assertEqual(report["status"], "ERROR")
        self.tool("--check", expect=2)
        self.tool("--model", self.source, expect=2)
        self.files["head_right"].unlink()
        self.tool("--normals-dir", self.maps, expect=2)

    def test_source_crop_does_not_change_view_alignment(self):
        crop = ("--crop", "4", "1", "84", "63")
        path = self.maps / "source.png"
        with Image.open(path) as image:
            tile = image.crop((4, 1, 84, 63))
        tile.save(path)
        self.tool("--normals-dir", self.maps, *crop)
        self.tool("--check", *crop)
        self.tool("--check", expect=2)
        with Image.open(self.out / "normals/source.png") as source:
            self.assertEqual(source.size, (80, 62))
        with Image.open(self.out / "normals/head_front.png") as front:
            self.assertEqual(front.size, (64, 64))

    def test_model_input_and_output_axes(self):
        from prepare_reference_normals import predict

        class Session:
            def run(inner, outputs, inputs):
                batch = inputs["input"]
                self.assertEqual(batch.shape, (1, 3, 512, 512))
                np.testing.assert_allclose(batch[0, :, 256, 256], [0, 0, 1])
                raw = np.zeros_like(batch)
                raw[:, 2] = 1
                raw[:, 1, :256] = .5
                raw[:, 1, 256:] = -.5
                raw[:, 0, :128] = 1
                return [raw]

        xyz = predict(Image.new("RGB", (128, 64), "red"), Session())
        self.assertEqual(xyz.shape, (64, 128, 3))
        self.assertGreater(xyz[10, 64, 1], 0)
        self.assertLess(xyz[55, 64, 1], 0)
        np.testing.assert_allclose(xyz[:, :, 0], 0)

    def test_advisory_clay_comparison_and_stale_evidence(self):
        reference = self.tool("--normals-dir", self.maps)
        stage = self.root / "build/qa/stage3"
        (stage / "normals").mkdir(parents=True)
        model = self.root / "build/stage3_assembled.glb"
        model.write_bytes(b"clay model fingerprint")
        hashes = {}
        for name in self.files.keys() - {"source"}:
            data = (self.out / f"normals/{name}.png").read_bytes()
            if name == "head_back":
                with Image.open(self.out / f"normals/{name}.png") as image:
                    values = np.array(image)
                fg = values.any(axis=2)
                values[fg] = 255 - values[fg]
                Image.fromarray(values).save(stage / f"normals/{name}.png")
                data = (stage / f"normals/{name}.png").read_bytes()
            else:
                (stage / f"normals/{name}.png").write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        manifest = {"modelSha256": hashlib.sha256(model.read_bytes()).hexdigest(), "views": hashes}
        verify = stage / "verify_report.json"
        verify.write_text(json.dumps({"ok": True, "clayNormals": manifest}), encoding="utf-8")

        def compare():
            result = self.cli("check_normals.py", "--source", self.source)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return json.loads((stage / "normal_comparison/normal_comparison.json").read_text(encoding="utf-8"))

        report = compare()
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(len(report["views"]), 4)
        self.assertAlmostEqual(report["views"]["head_left"]["mean_deg"], 0)
        self.assertAlmostEqual(report["views"]["head_back"]["p95_deg"], 180)
        with Image.open(stage / "normal_comparison/angles/head_back.png") as angles:
            self.assertEqual(angles.getpixel((30, 25)), 18000)
            self.assertEqual(angles.getpixel((0, 0)), 65535)
        (stage / "normals/head_right.png").write_bytes(b"stale")
        self.assertEqual(compare()["views"]["head_right"]["status"], "UNAVAILABLE")
        model.write_bytes(b"updated")
        self.assertEqual(compare()["status"], "UNAVAILABLE")
        model.write_bytes(b"clay model fingerprint")
        self.files["head_front"].write_bytes(b"modified reference")
        self.assertEqual(compare()["status"], "UNAVAILABLE")
        self.assertEqual(json.loads((self.out / "normal_report.json").read_text()), reference)
        self.assertEqual(json.loads(verify.read_text()), {"ok": True, "clayNormals": manifest})


class NormalAlignmentTests(unittest.TestCase):
    def test_known_angles_masked_holes_and_translation(self):
        from check_normals import compare_pair
        ref = np.zeros((40, 48, 3), dtype=np.float32)
        clay = np.zeros((60, 80, 3), dtype=np.float32)
        ref[5:35, 10:38] = (0, 0, 1)
        clay[15:45, 26:54] = (0, .5, np.sqrt(.75))
        ref[15:20, 21:27] = 0
        result, _, angles = compare_pair(ref, clay, "head_front")
        self.assertAlmostEqual(result["mean_deg"], 30, places=3)
        self.assertTrue(np.isnan(angles[26, 39]))
        self.assertTrue(np.isnan(angles[15, 30]))
        self.assertGreater(result["clay_only_px"], 0)
        self.assertLess(result["coverage"], 1)

    def test_projected_chin_is_not_refitted_to_minimize_normal_error(self):
        from check_normals import compare_pair
        ref = np.zeros((100, 100, 3), dtype=np.float32)
        ref[10:90, 10:90] = (0, 0, 1)
        result, _, angles = compare_pair(ref, ref, "head_front", (.5, .7, .2, .6, .7, 400), 200)
        self.assertEqual(result["registration"], "chin")
        self.assertTrue(np.isnan(angles[50, 15]))
        self.assertTrue(np.isfinite(angles[50, 40]))


class TexturePathTests(CliTest):
    def setUp(self):
        super().setUp()
        self.assets = self.root / "model" / "textures"
        self.assets.mkdir(parents=True)
        self.texture = self.assets / "red swatch.png"
        Image.new("RGBA", (2, 2), (255, 0, 0, 128)).save(self.texture)

    def load(self, uri):
        return load_glb_image_rgba({"images": [{"uri": uri}]}, b"", 0, self.assets.parent)

    def test_in_scope_textures_and_embedded_data(self):
        png = self.texture.read_bytes()
        for uri in ("textures/red%20swatch.png", "textures/red swatch.png",
                    "data:image/png;base64," + base64.b64encode(png).decode()):
            self.assertEqual(self.load(uri)[1], png)
        doc = {"images": [{"bufferView": 0}], "bufferViews": [{"byteLength": len(png)}]}
        self.assertEqual(load_glb_image_rgba(doc, png, 0)[1], png)

    def test_external_references_are_confined_to_the_model_directory(self):
        outside = self.root / "other.png"
        outside.write_bytes(self.texture.read_bytes())
        for uri in ("../other.png", "%2e%2e/other.png", "..\\other.png", str(outside),
                    outside.as_uri(), "https://example.invalid/texture.png"):
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                self.load(uri)

    def test_external_access_requires_an_explicit_texture_root(self):
        model = self.assets.parent / "swatch.glb"
        write_fixture(model, texture_uri="textures/red%20swatch.png")
        args = ["--model", model, "--out-dir", self.root / "checks"]
        denied = self.cli("check_textures.py", *args)
        self.assertEqual(denied.returncode, 2)
        self.assertIn("--texture-root", denied.stderr)
        allowed = self.cli("check_textures.py", *args, "--texture-root", self.assets.parent)
        self.assertIn(allowed.returncode, (0, 1), allowed.stderr)
        result = json.loads((self.root / "checks/texture_report.json").read_text())
        info = result["model_forensics"]
        self.assertEqual(info["model"], "model/swatch.glb")
        if info["atlas_review_sheet"]:
            self.assertTrue(info["atlas_review_sheet"].startswith("checks/"))
            self.assertTrue((self.root / info["atlas_review_sheet"]).is_file())

    def test_external_file_and_decoded_pixel_limits(self):
        for limit in ("_MAX_EXTERNAL_BYTES", "_MAX_EXTERNAL_PIXELS"):
            with self.subTest(limit=limit), patch("qa_lib.textures.uv_ops." + limit, 1):
                with self.assertRaises(ValueError):
                    self.load("textures/red%20swatch.png")

    def test_link_cannot_expand_the_allowed_directory(self):
        other = self.root / "sibling"
        other.mkdir()
        (other / "sample.png").write_bytes(self.texture.read_bytes())
        link = self.assets / "linked"
        if os.name == "nt" and shutil.which("node"):
            # Junctions do not require Windows Developer Mode.
            subprocess.run(["node", "-e", "require('node:fs').symlinkSync(process.argv[1],process.argv[2],'junction')",
                            other, link], check=True, timeout=15)
        else:
            link.symlink_to(other, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.load("textures/linked/sample.png")


class BatchTests(CliTest):
    def setUp(self):
        super().setUp()
        for folder in ("views", "renders"):
            (self.root / folder).mkdir()
        self.args = ("--views-dir", "views", "--renders-dir", "renders", "--out-dir", "qa")

    def image(self, folder, view):
        image = Image.new("RGB", (256, 256), "white")
        draw = ImageDraw.Draw(image)
        if view.startswith("head"):
            draw.ellipse((50, 15, 206, 237), fill="#493443")
            draw.ellipse((64, 65, 192, 210), fill="#f7caaa")
            for x in (87, 142):
                draw.ellipse((x, 115, x + 22, 138), fill="#332233")
        else:
            draw.ellipse((110, 8, 146, 47), fill="#493443")
            draw.rectangle((102, 43, 154, 134), fill="#305068")
            draw.rectangle((14, 47, 242, 58), fill="#305068")
            for x in (103, 132):
                draw.rectangle((x, 127, x + 21, 243), fill="#564037")
        image.save(self.root / folder / (view + ".png"))

    def test_batch_never_passes_a_partial_set(self):
        for folder in ("views", "renders"):
            self.image(folder, "head_front")
            self.image(folder, "body_front")
        self.image("views", "head_left")
        self.image("renders", "body_back")
        for script, missing in (
            ("check_silhouette.py", "head_left"),
            ("check_face_likeness.py", "head_left"),
            ("check_body_likeness.py", "head_back"),
            ("check_textures.py", "body_back"),
        ):
            with self.subTest(script=script):
                options = [] if script == "check_silhouette.py" else ["--allow-clay"]
                result = self.cli(script, *self.args, *options)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(missing + ".png", result.stderr)
                self.assertNotIn("PASS", result.stdout)

    def test_silhouette_single_pair_and_full_batch(self):
        self.image("views", "head_front")
        self.image("renders", "head_front")
        result = self.cli("check_silhouette.py", "--ref", "views/head_front.png",
                          "--render", "renders/head_front.png", "--kind", "head")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        views = {k + "_" + side for k in ("head", "body") for side in ("front", "left", "right", "back")}
        for name in views:
            for folder in ("views", "renders"):
                self.image(folder, name)
        result = self.cli("check_silhouette.py", *self.args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((self.root / "qa/silhouette_report.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report["views"]), views)

        (self.root / "renders/head_left.png").unlink()
        result = self.cli("check_silhouette.py", *self.args)
        self.assertEqual(result.returncode, 2)
        latest = json.loads((self.root / "qa/silhouette_report.json").read_text(encoding="utf-8"))
        self.assertEqual(latest["status"], "ERROR")
        self.assertNotIn("views", latest)

    def test_incomplete_checks_invalidate_all_report_destinations(self):
        for script, destinations, args in (
            ("audit_avatar.py", ["audit.json"], ["missing.vrm", "--json", "audit.json"]),
            ("check_topology.py", ["topo.json"], ["missing.glb", "--json", "topo.json"]),
            ("check_silhouette.py", ["qa/silhouette_report.json", "extra.json", "other.json"],
             [*self.args, "--json", "extra.json", "--out", "other.json"]),
            ("check_face_likeness.py", ["qa/face_likeness_report.json", "face.json"],
             [*self.args, "--json", "face.json"]),
            ("check_body_likeness.py", ["qa/body_likeness_report.json", "body.json"],
             [*self.args, "--json", "body.json"]),
            ("check_textures.py", ["qa/texture_report.json"], self.args),
            ("check_textures.py", ["custom.json"], [*self.args, "--json", "custom.json"]),
        ):
            with self.subTest(script=script, destinations=destinations):
                for dest in destinations:
                    f = self.root / dest
                    f.parent.mkdir(exist_ok=True)
                    f.write_text('{"status":"PASS","old":true}', encoding="utf-8")
                result = self.cli(script, *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                for dest in destinations:
                    current = json.loads((self.root / dest).read_text(encoding="utf-8"))
                    self.assertEqual(current["status"], "ERROR")
                    self.assertTrue(current["failures"])
                    self.assertNotIn("old", current)

    def test_requested_details_must_be_present_and_evaluable(self):
        for folder in ("views", "renders"):
            for side in ("front", "left", "right", "back"):
                self.image(folder, "body_" + side)
        cfg = self.root / "config"
        cfg.mkdir()
        path = cfg / "garment_details.json"
        for motifs in (None, [], [None], [{"box": []}], [{"view": "wrong", "box": [0, 0, 1, 1]}]):
            with self.subTest(motifs=motifs):
                if motifs is not None:
                    path.write_text(json.dumps({"motifs": motifs}), encoding="utf-8")
                options = [] if motifs == [] else ["--details", str(path)]
                result = self.cli("check_textures.py", *self.args, *options)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                data = json.loads((self.root / "qa/texture_report.json").read_text())
                self.assertEqual(data["status"], "ERROR")
        path.write_text(json.dumps({"motifs": [
            {"kind": "texture_motif", "view": "body_front", "box": [.46, .2, .54, .35]}
        ]}), encoding="utf-8")
        result = self.cli("check_textures.py", *self.args, "--allow-clay")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        data = json.loads((self.root / "qa/texture_report.json").read_text())
        self.assertEqual(data["garment_motifs"]["motifs"][0]["status"], "SKIP_CLAY")
        self.assertEqual(data["garment_motifs"]["details_manifest"], "config/garment_details.json")

    def test_all_required_pairs_allow_complete_likeness_and_texture_batches(self):
        for kind in ("head", "body"):
            for side in ("front", "left", "right", "back"):
                for folder in ("views", "renders"):
                    self.image(folder, f"{kind}_{side}")
        for script in ("check_face_likeness.py", "check_body_likeness.py", "check_textures.py"):
            with self.subTest(script=script):
                result = self.cli(script, *self.args, "--allow-clay")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def write_fixture(path, *, weight=1.0, delta=0.01, swap=False, remap=False, secondary=False,
                  texture_uri=None):
    """Two small skinned triangles. Two nontrivial inverse binds cancel at rest."""
    data = bytearray()
    views, accessors = [], []

    def accessor(values, kind, dtype="<f4"):
        a = np.asarray(values, dtype=dtype)
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": a.nbytes})
        data.extend(a.tobytes())
        accessors.append({"bufferView": len(views) - 1, "type": kind,
                          "componentType": 5126 if dtype == "<f4" else 5123, "count": len(a)})
        return len(accessors) - 1

    bones = sorted(REQUIRED_54_HUMANOID_BONES)
    nodes = [{"name": b} for b in bones]
    joint_ids = [bones.index("hips"), bones.index("head")]
    matrices = np.stack([np.eye(4), np.eye(4)])
    for i, joint in enumerate(joint_ids):
        nodes[joint]["translation"] = [0, i + 0.5, 0]
        matrices[i, 3, 1] = -(i + 0.5)
    if swap:
        joint_ids.reverse()
        matrices = matrices[::-1]
    skin = {"joints": joint_ids, "inverseBindMatrices": accessor(matrices, "MAT4")}
    attrs = {
        "NORMAL": accessor([[0, 0, 1]] * 3, "VEC3"),
        "TEXCOORD_0": accessor([[0, 0], [1, 0], [0, 1]], "VEC2"),
    }
    for group in range(2 if secondary else 1):
        active = group == int(secondary)
        attrs[f"JOINTS_{group}"] = accessor([[int(remap and active), 0, 0, 0]] * 3, "VEC4", "<u2")
        attrs[f"WEIGHTS_{group}"] = accessor([[int(active), 0, 0, 0]] * 3, "VEC4")
    meshes = []
    morphs = sorted(REQUIRED_26_EA_MORPHS)
    for name, y in (("Body", 0), ("Face", 1.4)):
        pos = accessor([[0, y, 0], [0.2, y, 0], [0, y + 0.2, 0]], "VEC3")
        prim = {"material": 0, "attributes": dict(attrs, POSITION=pos)}
        mesh = {"name": name, "primitives": [prim]}
        if name == "Face":
            displacement = accessor([[0, delta, 0]] * 3, "VEC3")
            prim["targets"] = [{"POSITION": displacement}] * len(morphs)
            mesh["extras"] = {"targetNames": morphs}
        nodes.append({"name": name, "mesh": len(meshes), "skin": 0})
        meshes.append(mesh)
    expression = {"morphTargetBinds": [{"node": len(nodes) - 1, "index": 0, "weight": weight}],
                  "overrideBlink": "block", "overrideLookAt": "block", "overrideMouth": "block"}
    vrm = {
        "specVersion": "1.0", "lookAt": {"type": "bone"},
        "meta": {"name": "test", "authors": ["test"], "licenseUrl": "https://vrm.dev/licenses/1.0/"},
        "humanoid": {"humanBones": {b: {"node": i} for i, b in enumerate(bones)}},
        "expressions": {"preset": {e: expression for e in REQUIRED_PRESET_EXPRESSIONS},
                        "custom": {e: expression for e in REQUIRED_CUSTOM_EXPRESSIONS}},
    }
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "skins": [skin], "meshes": meshes,
        "buffers": [{"byteLength": len(data)}], "bufferViews": views, "accessors": accessors,
        "materials": [{"extensions": {"VRMC_materials_mtoon": {"specVersion": "1.0"}}}],
        "extensionsUsed": ["VRMC_vrm", "VRMC_materials_mtoon"], "extensions": {"VRMC_vrm": vrm},
    }
    if texture_uri:
        doc["images"] = [{"uri": texture_uri}]
        doc["textures"] = [{"source": 0}]
        doc["materials"][0]["pbrMetallicRoughness"] = {"baseColorTexture": {"index": 0}}
    header = json.dumps(doc, sort_keys=True).encode()
    header += b" " * (-len(header) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(data), len(header), b"JSON")
                     + header + struct.pack("<I4s", len(data), b"BIN\0") + data)


@unittest.skipUnless(shutil.which("node"), "requires Node.js")
class OfflinePreviewTests(CliTest):
    def test_reject_model_as_html_destination_before_bundling(self):
        model = self.root / "sample.vrm"
        write_fixture(model)
        original = model.read_bytes()
        alias = self.root / "alias.html"
        os.link(model, alias)
        for output in ("sample.vrm", "./sample.vrm", "alias.html", "different.glb"):
            with self.subTest(output=output):
                run = subprocess.run(["node", SCRIPTS / "build_preview.mjs", "sample.vrm", output],
                                     cwd=self.root, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("HTML destination", run.stderr)
                self.assertEqual(model.read_bytes(), original)
                self.assertTrue(alias.samefile(model))
                self.assertEqual(set(self.root.iterdir()), {model, alias})


class PreservationTests(CliTest):
    def audit(self, stage=7, scope=None, secondary=False, **changes):
        write_fixture(self.root / "prev.vrm", secondary=secondary)
        write_fixture(self.root / "next.vrm", secondary=secondary, **changes)
        options = ["--preserve-scope", scope] if scope else []
        result = self.cli("audit_avatar.py", "next.vrm", "--stage", str(stage), "--anatomy-mode", "culled",
                          "--preserve-from", "prev.vrm", "--json", "audit.json", *options)
        self.assertIn(result.returncode, (0, 1), result.stdout + result.stderr)
        report = json.loads((self.root / "audit.json").read_text(encoding="utf-8"))
        self.assertFalse([f for f in report["failures"] if not f.startswith("[PRESERVATION:")], report["failures"])
        self.assertEqual(result.returncode, int(bool(report["preservation_diffs"])))
        return report["preservation_diffs"]

    def test_release_rejects_binding_change(self):
        self.assertTrue(self.audit(weight=0.5))

    def test_release_rejects_face_morph_change(self):
        self.assertTrue(self.audit(delta=0.03))

    def test_stage6_and_explicit_expression_edits_still_allowed(self):
        self.assertFalse(self.audit(stage=6, weight=0.5, delta=0.03))
        self.assertFalse(self.audit(scope="non-face", weight=0.5, delta=0.03))
        self.assertFalse(self.audit())

    def test_joint_table_swap_changes_the_bound_bone(self):
        for secondary in (False, True):
            with self.subTest(secondary=secondary):
                self.assertTrue(self.audit(secondary=secondary, swap=True))

    def test_consistent_slot_remap_preserves_binding(self):
        for secondary in (False, True):
            with self.subTest(secondary=secondary):
                self.assertFalse(self.audit(secondary=secondary, swap=True, remap=True))

    def test_rebinding_without_palette_swap_is_still_detected(self):
        self.assertTrue(self.audit(stage=6, remap=True))


class RegressionEdgeCaseTests(CliTest):
    def test_long_portrait_handles_empty_foreground_mask(self):
        filled = np.zeros((128, 128), dtype=bool)
        filled[10:121, 40:88] = True
        empty = np.zeros((128, 128), dtype=bool)
        landmarks = (0.5, 0.5, 0.1, 0.5, 0.5, 300.0)
        for name, ref_m, ren_m in (("empty_ren", filled, empty), ("empty_ref", empty, filled)):
            with self.subTest(case=name):
                res = _long_portrait(ref_m, ren_m, (10, 120), (10, 120), landmarks, 220.0)
                self.assertIsNone(res)

    def test_report_outputs_does_not_overwrite_with_error_on_system_exit_zero(self):
        out = self.root / "clean_exit.json"
        with self.assertRaises(SystemExit) as ctx:
            with report_outputs(out):
                raise SystemExit(0)
        self.assertEqual(ctx.exception.code, 0)
        if out.exists():
            self.assertNotEqual(json.loads(out.read_text(encoding="utf-8")).get("status"), "ERROR")

    def test_extract_primitive_triangles_rejects_malformed_index_accessor(self):
        raw = np.array([0, 1, 2, 0, 1, 2], dtype="<u2").tobytes()
        for label, acc in (
            ("normalized", {"bufferView": 0, "componentType": 5123, "count": 3, "type": "SCALAR", "normalized": True}),
            ("non_scalar", {"bufferView": 0, "componentType": 5123, "count": 3, "type": "VEC2"}),
        ):
            with self.subTest(case=label):
                gltf = {
                    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(raw)}],
                    "accessors": [acc],
                }
                with self.assertRaises(ValueError):
                    extract_primitive_triangles(gltf, raw, {"indices": 0, "mode": 4}, 3)

    def test_run_cpu_handles_null_geometry_in_gate_json(self):
        folder = self.root / "build/qa/stage3"
        folder.mkdir(parents=True)
        (folder / "gate.json").write_text('{"geometry": null}', encoding="utf-8")
        report = check_cpu_reports(folder)
        self.assertEqual(report, folder / "clearance.json")


def _minimal_gate_info(**overrides):
    """Minimal clean Stage 3/6 info dictionary for unit-testing evaluate_gates()."""
    base = {
        "tris": 45000,
        "outline_tris": 0,
        "primitives": 12,
        "materials": 8,
        "nonfinite_verts": 0,
        "nonfinite_uv_verts": 0,
        "degen_tris": 0,
        "zero_edges": 0,
        "body_nonmanifold": 0,
        "face_nonmanifold": 0,
        "detached_trims": [],
        "garment_cliff_spikes": [],
        "face_jaw_pinch_mm": 1.0,
        "face_oblique_cheek_hollow_mm": 0.8,
        "face_expr_cheek_hollow_delta_mm": 0.0,
        "hair_comp_count": 18,
        "hair_tip_std_mm": 22.0,
        "height_m": 1.60,
        "width_m": 0.50,
        "global_min": [-0.25, 0.0, -0.15],
        "global_max": [0.25, 1.60, 0.15],
        "has_body_mesh": True,
        "body_min": [-0.24, 0.0, -0.12],
        "body_max": [0.24, 1.50, 0.12],
        "body_mesh_count": 1,
        "human_bones": sorted(REQUIRED_54_HUMANOID_BONES),
        "skins": 1,
        "skinned_verts": 20000,
        "weight_bad_verts": 0,
        "oob_joint_verts": 0,
        "left_hand_verts": 300,
        "right_hand_verts": 300,
        "left_distal_verts": 150,
        "right_distal_verts": 150,
        "left_finger_chains": ["Index", "Little", "Middle", "Ring", "Thumb"],
        "right_finger_chains": ["Index", "Little", "Middle", "Ring", "Thumb"],
        "oversized_imgs": [],
        "est_bc7_mib": 16.0,
        "cross_atlas_meshes": [],
        "missing_tangents_on_normalmap": 0,
        "mtoon_materials": 8,
        "unlit_only_materials": 0,
        "unlit_only_mat_names": [],
        "pbr_orm_materials": 4,
        "normal_mapped_materials": 4,
        "flat_basecolor_imgs": [],
        "harsh_skin_outlines": [],
        "dark_skin_outline_warnings": [],
        "broken_mask_alpha_mats": [],
        "unused_hair_alpha_mats": [],
        "outlined_colors": [("Skin", (0.4, 0.25, 0.2)), ("Cloth", (0.2, 0.2, 0.3))],
        "shoe_len_m": 0.21,
        "extensions_used": ["VRMC_vrm", "VRMC_materials_mtoon", "VRMC_springBone"],
        "has_vrm1": False,
        "missing_26_ea_morphs": [],
        "eye_gaze_clearance": {},
    }
    base.update(overrides)
    return base


class PromptStandardsGateTests(unittest.TestCase):
    def test_quarter_step_blink_transition_clearance(self):
        from qa_lib.audit.eye_clearance import _audit_eye_gaze_blink_clearance
        from qa_lib.audit.gates import evaluate_gates

        pivot = np.array([0.035, 1.520, 0.080], dtype=np.float64)
        radius = 0.012  # 12 mm spherical eyeball
        n_lat, n_lon = 24, 48
        verts = [[0.0, radius, 0.0], [0.0, -radius, 0.0]]
        for i in range(1, n_lat):
            th = np.pi * i / n_lat
            sy, sr = np.cos(th), np.sin(th)
            for j in range(n_lon):
                ph = 2.0 * np.pi * j / n_lon
                verts.append([radius * sr * np.cos(ph), radius * sy, radius * sr * np.sin(ph)])
        tris = []
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([0, 2 + j, 2 + jn])
            base_last = 2 + (n_lat - 2) * n_lon
            tris.append([1, base_last + jn, base_last + j])
        for i in range(n_lat - 2):
            r0 = 2 + i * n_lon
            r1 = r0 + n_lon
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                tris.append([r0 + j, r1 + j, r1 + jn])
                tris.append([r0 + j, r1 + jn, r0 + jn])
        eye_pos = np.asarray(verts, dtype=np.float64) + pivot[None, :]
        eye_idx = np.asarray(tris, dtype=np.int64)

        # Single linear eyelid morph chord P(w) = P0 + w*D relative to pivot:
        #   w = 0.00 -> (0, +1.00R, +0.40R), |P| = 1.077R > R (clear)
        #   w = 0.25 -> (0, +0.50R, +0.71R), |P| = 0.868R < R (pokes ~1.58 mm inside cornea!)
        #   w = 0.50 -> (0,  0.00R, +1.02R), |P| = 1.020R > R (clear!)
        #   w = 0.75 -> (0, -0.50R, +1.33R), |P| = 1.421R > R (clear!)
        #   w = 1.00 -> (0, -1.00R, +1.64R), |P| = 1.921R > R (clear!)
        p0_rel = np.array([
            [-0.0001, 1.00 * radius, 0.40 * radius],
            [0.0001, 1.00 * radius, 0.40 * radius],
            [0.0, 1.01 * radius, 0.40 * radius],
        ], dtype=np.float64)
        face_pos = p0_rel + pivot[None, :]
        face_idx = np.array([[0, 1, 2]], dtype=np.int64)
        chord_delta = np.tile(np.array([[0.0, -2.00 * radius, 1.24 * radius]], dtype=np.float64), (3, 1))
        safe_delta = np.tile(np.array([[0.0, -0.60 * radius, 0.85 * radius]], dtype=np.float64), (3, 1))

        def _make_prims(delta):
            return [
                {"mname": "Eye_L", "mat_name": "Mat_Eye", "pos": eye_pos, "nrm": None, "idx": eye_idx, "is_out": False},
                {
                    "mname": "Face", "mat_name": "Mat_Face_Skin", "pos": face_pos, "nrm": None,
                    "idx": face_idx, "is_out": False, "blink_deltas": {"EA_blink": delta},
                },
            ]

        eye_bones = {"leftEye": pivot}
        res_sag = _audit_eye_gaze_blink_clearance(_make_prims(chord_delta), eye_bones, fwd_dir=1.0)
        self.assertIsNotNone(res_sag["min_blink_clear_mm"])
        self.assertLess(res_sag["min_blink_clear_mm"], -1.0)
        self.assertIn("EA_blink@0.25", res_sag["worst_blink_label"])
        fails_sag, _ = evaluate_gates(_minimal_gate_info(eye_gaze_clearance=res_sag), stage=6)
        self.assertTrue(any("EA_blink eyelid pokes inside Eye/Cornea" in f and "@0.25" in f for f in fails_sag), fails_sag)

        res_safe = _audit_eye_gaze_blink_clearance(_make_prims(safe_delta), eye_bones, fwd_dir=1.0)
        if res_safe["min_blink_clear_mm"] is not None:
            self.assertGreater(res_safe["min_blink_clear_mm"], 0.1)
        fails_safe, _ = evaluate_gates(_minimal_gate_info(eye_gaze_clearance=res_safe), stage=6)
        self.assertFalse(any("EA_blink" in f for f in fails_safe), fails_safe)

    def test_oblique_3d_cheek_hollow_and_expression_collapse(self):
        from qa_lib.audit.gates import evaluate_gates
        from qa_lib.audit.geometry import audit_world_geometry

        n_th, n_ph = 72, 144
        thetas = np.linspace(0.02, np.pi - 0.02, n_th)
        phis = np.linspace(-np.pi, np.pi, n_ph, endpoint=False)
        th, ph = np.meshgrid(thetas, phis, indexing="ij")
        rx, ry, rz = 0.071, 0.109, 0.088
        x0 = (rx * np.sin(th) * np.sin(ph)).ravel()
        y0 = (1.537 - ry * np.cos(th)).ravel()
        z0 = (0.016 + rz * np.sin(th) * np.cos(ph)).ravel()
        y_rel = (y0 - (1.537 - ry)) / (2.0 * ry)
        # Add anime nose tip, delicate lips, and recessed orbital eye sockets
        z_base = (
            z0
            + 0.013 * np.exp(-((x0 / 0.008) ** 2 + ((y_rel - 0.285) / 0.055) ** 2)) * (z0 > 0.05)
            + 0.004 * np.exp(-((x0 / 0.012) ** 2 + ((y_rel - 0.150) / 0.035) ** 2)) * (z0 > 0.05)
        )
        for sx in (-1.0, 1.0):
            z_base = z_base - 0.008 * np.exp(-(((x0 - sx * 0.0315) / 0.018) ** 2 + ((y_rel - 0.435) / 0.045) ** 2)) * (z0 > 0.04)

        pos_clean = np.column_stack([x0, y0, z_base])
        nrm_clean = np.column_stack([x0 / (rx ** 2), (y0 - 1.537) / (ry ** 2), (z0 - 0.016) / (rz ** 2)])
        nrm_clean /= np.linalg.norm(nrm_clean, axis=1, keepdims=True)
        tris = []
        for i in range(n_th - 1):
            r_a = i * n_ph
            r_b = (i + 1) * n_ph
            for j in range(n_ph):
                jn = (j + 1) % n_ph
                tris.append([r_a + j, r_b + j, r_b + jn])
                tris.append([r_a + j, r_b + jn, r_a + jn])
        idx = np.asarray(tris, dtype=np.int64)

        # 3/4 anterior-lateral malar-to-jaw cheek indentation (leaves lateral frontal max-X width untouched!)
        hollow_delta = np.zeros_like(pos_clean)
        for sx in (-1.0, 1.0):
            w_chk = np.exp(-(((x0 - sx * 0.030) / 0.019) ** 2 + ((y_rel - 0.24) / 0.075) ** 2)) * (z0 > 0.045)
            hollow_delta[:, 2] -= 0.0135 * w_chk
            hollow_delta[:, 0] -= sx * 0.0075 * w_chk

        def _audit_face(pos_arr, expr_deltas=None):
            wp = {
                "mname": "Face", "m_is_body": False, "mat_name": "Mat_Face",
                "pos": pos_arr, "nrm": nrm_clean, "idx": idx, "is_out": False,
            }
            if expr_deltas:
                wp["expr_deltas"] = expr_deltas
            return audit_world_geometry([wp], 1.60, np.array([-0.2, 0.0, -0.1]), 1.0)

        clean_stats = _audit_face(pos_clean)
        self.assertLess(clean_stats["face_jaw_pinch_mm"], 2.0)
        self.assertLess(clean_stats["face_oblique_cheek_hollow_mm"], 2.0)
        f_clean, w_clean = evaluate_gates(_minimal_gate_info(**clean_stats), stage=3)
        self.assertFalse([f for f in f_clean if "cheek" in f.lower()], f_clean)
        self.assertFalse([w for w in w_clean if "oblique cheek" in w.lower()], w_clean)

        sunken_stats = _audit_face(pos_clean + hollow_delta)
        self.assertAlmostEqual(sunken_stats["face_jaw_pinch_mm"], clean_stats["face_jaw_pinch_mm"], delta=0.5)
        self.assertLess(sunken_stats["face_jaw_pinch_mm"], 5.0)
        self.assertGreater(sunken_stats["face_oblique_cheek_hollow_mm"], 7.5)
        f_sunk, _ = evaluate_gates(_minimal_gate_info(**sunken_stats), stage=3)
        self.assertTrue(any("oblique cheek silhouette has sunken hollow" in f for f in f_sunk), f_sunk)

        expr_stats = _audit_face(pos_clean, expr_deltas={"EA_happy": hollow_delta})
        self.assertLess(expr_stats["face_oblique_cheek_hollow_mm"], 2.0)
        self.assertGreater(expr_stats["face_expr_cheek_hollow_delta_mm"], 5.0)
        f_expr, _ = evaluate_gates(_minimal_gate_info(**expr_stats), stage=6)
        self.assertTrue(any("smile/speech morph caves cheek inward" in f for f in f_expr), f_expr)

    def test_strabismus_vergence_and_catchlight_alignment(self):
        from qa_lib.cv.face_align import crown_chin_align_front
        from qa_lib.cv.face_anchors import load_rgb_fg_holefilled
        from qa_lib.cv.face_eval_front import evaluate_front

        def _make_face_png(path, gaze_inward_px=0, catchlight="normal"):
            img = Image.new("RGB", (512, 512), (255, 255, 255))
            d = ImageDraw.Draw(img)
            d.ellipse((100, 30, 412, 470), fill=(72, 52, 84))
            d.ellipse((132, 125, 380, 420), fill=(247, 206, 178))
            d.line((242, 376, 270, 376), fill=(195, 115, 115), width=3)
            for side, cx in ((-1, 196), (1, 316)):
                d.ellipse((cx - 29, 258, cx + 29, 294), fill=(250, 250, 252))
                icx = cx + (-side) * gaze_inward_px
                d.ellipse((icx - 15, 260, icx + 15, 292), fill=(46, 108, 210))
                d.ellipse((icx - 6, 270, icx + 6, 284), fill=(18, 24, 48))
                if catchlight == "normal":
                    d.ellipse((icx - 9, 265, icx - 2, 272), fill=(255, 255, 255))
                elif catchlight == "shifted":
                    d.ellipse((icx + 3, 280, icx + 10, 287), fill=(255, 255, 255))
                d.arc((cx - 32, 252, cx + 32, 288), start=190, end=350, fill=(28, 20, 30), width=5)
            img.save(path)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_face_png(root / "ref.png", gaze_inward_px=0, catchlight="normal")
            _make_face_png(root / "aligned.png", gaze_inward_px=0, catchlight="normal")
            _make_face_png(root / "cross.png", gaze_inward_px=10, catchlight="normal")
            _make_face_png(root / "missing_cl.png", gaze_inward_px=0, catchlight="missing")
            _make_face_png(root / "shifted_cl.png", gaze_inward_px=0, catchlight="shifted")

            rr, rf, _ = load_rgb_fg_holefilled(str(root / "ref.png"))
            ref_d = crown_chin_align_front(rr, rf)

            def _eval(name, strict=False):
                mr, mf, _ = load_rgb_fg_holefilled(str(root / f"{name}.png"))
                ren_d = crown_chin_align_front(mr, mf, ref_d=ref_d)
                st, fl = evaluate_front(ref_d, ren_d, 220.0, strict_pixel_gates=strict)
                return st, fl, st.get("_warnings", [])

            st_ok, fl_ok, wn_ok = _eval("aligned", strict=True)
            self.assertIsNotNone(st_ok["iris_vergence_error"])
            self.assertLess(st_ok["iris_vergence_error"], 0.05)
            self.assertIsNotNone(st_ok["catchlight_drift_px"])
            self.assertLess(st_ok["catchlight_drift_px"], 1.0)
            self.assertFalse(any("[Iris_Gaze_Vergence]" in m for m in fl_ok + wn_ok))
            self.assertFalse(any("[Catchlight_Center_Drift]" in m for m in fl_ok + wn_ok))

            st_cr, fl_cr, wn_cr = _eval("cross", strict=False)
            self.assertGreater(st_cr["iris_vergence_error"], 0.24)
            self.assertTrue(any("[Iris_Gaze_Vergence]" in m for m in fl_cr + wn_cr), fl_cr + wn_cr)
            _, fl_cr_strict, _ = _eval("cross", strict=True)
            self.assertTrue(any("[Iris_Gaze_Vergence]" in m for m in fl_cr_strict), fl_cr_strict)

            for cl_case in ("missing_cl", "shifted_cl"):
                with self.subTest(catchlight_case=cl_case):
                    st_cl, _, wn_cl = _eval(cl_case, strict=False)
                    self.assertGreater(st_cl["catchlight_drift_px"], 8.0)
                    self.assertTrue(any("[Catchlight_Center_Drift]" in w for w in wn_cl), wn_cl)
                    _, fl_cl_strict, _ = _eval(cl_case, strict=True)
                    self.assertTrue(any("[Catchlight_Center_Drift]" in f for f in fl_cl_strict), fl_cl_strict)

    def test_bright_iris_white_catchlight_detection(self):
        from qa_lib.cv.face_align import crown_chin_align_front
        from qa_lib.cv.face_anchors import hex_to_lab, load_rgb_fg_holefilled
        from qa_lib.cv.face_eval_front import evaluate_front

        # Bright pastel/sky-cyan iris (#6EDAF5 -> CIELAB L* ~ 82.6, C* ~ 32) that previously pushed
        # cl_L_thr = iris_med_L + 22 > 100.0 and blinded #FFFFFF catchlight detection!
        iris_rgb = (110, 218, 245)
        iris_L = float(hex_to_lab("#6EDAF5")[0])
        self.assertGreater(iris_L, 80.0)
        self.assertLess(iris_L, 86.0)

        def _make_bright_iris_png(path, catchlight="normal"):
            img = Image.new("RGB", (512, 512), (255, 255, 255))
            d = ImageDraw.Draw(img)
            d.ellipse((100, 30, 412, 470), fill=(72, 52, 84))
            d.ellipse((132, 125, 380, 420), fill=(247, 206, 178))
            d.line((242, 376, 270, 376), fill=(195, 115, 115), width=3)
            for cx in (196, 316):
                d.ellipse((cx - 29, 258, cx + 29, 294), fill=(250, 250, 252))
                d.ellipse((cx - 15, 260, cx + 15, 292), fill=iris_rgb)
                d.ellipse((cx - 4, 272, cx + 4, 280), fill=(52, 115, 145))
                if catchlight == "normal":
                    # Near upper-left iris rim adjacent to bright white sclera
                    d.ellipse((cx - 12, 264, cx - 5, 271), fill=(255, 255, 255))
                elif catchlight == "shifted":
                    d.ellipse((cx + 3, 280, cx + 10, 287), fill=(255, 255, 255))
                d.arc((cx - 32, 252, cx + 32, 288), start=190, end=350, fill=(28, 20, 30), width=5)
            img.save(path)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bright_iris_png(root / "ref.png", catchlight="normal")
            _make_bright_iris_png(root / "ok.png", catchlight="normal")
            _make_bright_iris_png(root / "missing.png", catchlight="missing")
            _make_bright_iris_png(root / "shifted.png", catchlight="shifted")

            rr, rf, _ = load_rgb_fg_holefilled(str(root / "ref.png"))
            ref_d = crown_chin_align_front(rr, rf)

            def _eval_case(name, strict=False):
                mr, mf, _ = load_rgb_fg_holefilled(str(root / f"{name}.png"))
                ren_d = crown_chin_align_front(mr, mf, ref_d=ref_d)
                st, fl = evaluate_front(ref_d, ren_d, 220.0, strict_pixel_gates=strict)
                return st, fl, st.get("_warnings", [])

            st_ok, fl_ok, wn_ok = _eval_case("ok", strict=True)
            self.assertIsNotNone(st_ok["catchlight_drift_px"])
            self.assertLess(st_ok["catchlight_drift_px"], 1.0)
            self.assertFalse(any("[Catchlight_Center_Drift]" in m for m in fl_ok + wn_ok))

            for cl_case in ("missing", "shifted"):
                with self.subTest(bright_iris_case=cl_case):
                    st_bad, _, wn_bad = _eval_case(cl_case, strict=False)
                    self.assertIsNotNone(st_bad["catchlight_drift_px"])
                    self.assertGreater(st_bad["catchlight_drift_px"], 8.0)
                    self.assertTrue(any("[Catchlight_Center_Drift]" in w for w in wn_bad), wn_bad)
                    _, fl_bad_strict, _ = _eval_case(cl_case, strict=True)
                    self.assertTrue(any("[Catchlight_Center_Drift]" in f for f in fl_bad_strict), fl_bad_strict)

    def test_compound_head_ears_names_and_petite_hair_scale_gates(self):
        from qa_lib.audit.gates import evaluate_gates
        from qa_lib.audit.geometry import audit_world_geometry
        from qa_lib.mesh_roles import is_face_jaw_subpart_only

        for mname, mat_name in (
            ("Head_Ears", "Mat_Face"),
            ("Face_Ears", ""),
            ("Face", "Mat_Face_Ears"),
            ("Face_Skin_Lips", "Mat_Skin_Lips"),
            ("", "Mat_Face_Ears"),
        ):
            self.assertFalse(is_face_jaw_subpart_only(mname, mat_name), (mname, mat_name))
        for mname, mat_name in (
            ("Face", "Mat_Ear"),
            ("Face", "Mat_Lips"),
            ("Ears", "Mat_Skin"),
            ("Face_Blush", "Mat_Face"),
            ("Face", "Mat_Face_Sticker"),
            ("", "Mat_Ear"),
        ):
            self.assertTrue(is_face_jaw_subpart_only(mname, mat_name), (mname, mat_name))

        n_th, n_ph = 72, 144
        thetas = np.linspace(0.02, np.pi - 0.02, n_th)
        phis = np.linspace(-np.pi, np.pi, n_ph, endpoint=False)
        th, ph = np.meshgrid(thetas, phis, indexing="ij")
        rx, ry, rz = 0.071, 0.109, 0.088
        x0 = (rx * np.sin(th) * np.sin(ph)).ravel()
        y0 = (1.537 - ry * np.cos(th)).ravel()
        z0 = (0.016 + rz * np.sin(th) * np.cos(ph)).ravel()
        y_rel = (y0 - (1.537 - ry)) / (2.0 * ry)
        z_sunk = z0.copy()
        x_sunk = x0.copy()
        for sx in (-1.0, 1.0):
            w_chk = np.exp(-(((x0 - sx * 0.030) / 0.019) ** 2 + ((y_rel - 0.24) / 0.075) ** 2)) * (z0 > 0.045)
            z_sunk -= 0.0135 * w_chk
            x_sunk -= sx * 0.0075 * w_chk
        pos_sunk = np.column_stack([x_sunk, y0, z_sunk])
        nrm = np.column_stack([x0 / (rx ** 2), (y0 - 1.537) / (ry ** 2), (z0 - 0.016) / (rz ** 2)])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        tris = []
        for i in range(n_th - 1):
            r_a, r_b = i * n_ph, (i + 1) * n_ph
            for j in range(n_ph):
                jn = (j + 1) % n_ph
                tris.append([r_a + j, r_b + j, r_b + jn])
                tris.append([r_a + j, r_b + jn, r_a + jn])
        idx = np.asarray(tris, dtype=np.int64)

        for mname, mat_name in (
            ("Head_Ears", "Mat_Face"),
            ("Face_Ears", "Mat_Face_Ears"),
            ("Face_Skin_Lips", "Mat_Skin"),
            ("Ear_Head_Face", "Mat_Ear"),
        ):
            with self.subTest(mname=mname, mat_name=mat_name):
                wp = {
                    "mname": mname, "m_is_body": False, "mat_name": mat_name,
                    "pos": pos_sunk, "nrm": nrm, "idx": idx, "is_out": False,
                }
                st = audit_world_geometry([wp], 1.60, np.array([-0.2, 0.0, -0.1]), 1.0)
                self.assertGreater(st["face_oblique_cheek_hollow_mm"], 7.5)
                fails, _ = evaluate_gates(_minimal_gate_info(**st), stage=3)
                self.assertTrue(any("oblique cheek silhouette has sunken hollow" in f for f in fails), fails)

        # Blush decal sub-mesh must still remain excluded from cheek/jaw gates
        wp_blush = {
            "mname": "Face_Blush", "m_is_body": False, "mat_name": "Mat_Blush",
            "pos": pos_sunk, "nrm": nrm, "idx": idx, "is_out": False,
        }
        st_blush = audit_world_geometry([wp_blush], 1.60, np.array([-0.2, 0.0, -0.1]), 1.0)
        self.assertEqual(st_blush["face_oblique_cheek_hollow_mm"], 0.0)

        # Petite hair_head_scale < 1.0 at Stage 4 must NOT tighten Stage 3 jaw/cheek thresholds below 1.0x
        petite_info = _minimal_gate_info(
            height_m=1.35, hair_head_scale=0.75,
            face_jaw_pinch_mm=4.2, face_oblique_cheek_hollow_mm=4.2,
        )
        f_petite, w_petite = evaluate_gates(petite_info, stage=4)
        self.assertFalse([m for m in f_petite + w_petite if "cheek" in m.lower() or "jaw" in m.lower()], f_petite + w_petite)

    def test_dim_ao_sclera_thick_outer_lashes_and_soft_capped_catchlight(self):
        from qa_lib.cv.face_align import crown_chin_align_front
        from qa_lib.cv.face_anchors import load_rgb_fg_holefilled
        from qa_lib.cv.face_eval_front import evaluate_front

        def _make_portrait(path, *, sclera_rgb=(250, 250, 252), thick_outer_lash=False,
                           skin_rgb=(247, 206, 178), iris_rgb=(46, 108, 210), catchlight_rgb=(255, 255, 255)):
            img = Image.new("RGB", (512, 512), (255, 255, 255))
            d = ImageDraw.Draw(img)
            d.ellipse((100, 30, 412, 470), fill=(72, 52, 84))
            d.ellipse((132, 125, 380, 420), fill=skin_rgb)
            d.line((242, 376, 270, 376), fill=(195, 115, 115), width=3)
            for side, cx in ((-1, 196), (1, 316)):
                if thick_outer_lash:
                    # Thick dark temporal eyelash wall (L* ~ 17) spanning full vertical eye height
                    if side < 0:
                        d.rectangle((cx - 41, 258, cx - 28, 294), fill=(42, 38, 46))
                    else:
                        d.rectangle((cx + 28, 258, cx + 41, 294), fill=(42, 38, 46))
                d.ellipse((cx - 29, 258, cx + 29, 294), fill=sclera_rgb)
                d.ellipse((cx - 15, 260, cx + 15, 292), fill=iris_rgb)
                d.ellipse((cx - 5, 271, cx + 5, 281), fill=(24, 48, 84))
                if catchlight_rgb is not None:
                    # Limbal catchlight near upper-left iris rim
                    d.ellipse((cx - 13, 264, cx - 7, 270), fill=catchlight_rgb)
                d.arc((cx - 32, 252, cx + 32, 288), start=190, end=350, fill=(28, 20, 30), width=5)
            img.save(path)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) [H4] Dim AO-shaded render sclera (sRGB 190 -> L* ~ 77) flanked by thick dark outer eyelashes (L* ~ 17)
            _make_portrait(root / "ref.png", sclera_rgb=(250, 250, 252), thick_outer_lash=False)
            _make_portrait(root / "ren_dim_ao.png", sclera_rgb=(190, 190, 194), thick_outer_lash=True)

            rr, rf, _ = load_rgb_fg_holefilled(str(root / "ref.png"))
            ref_d = crown_chin_align_front(rr, rf)
            mr, mf, _ = load_rgb_fg_holefilled(str(root / "ren_dim_ao.png"))
            ren_d = crown_chin_align_front(mr, mf, ref_d=ref_d)
            st_ao, fl_ao = evaluate_front(ref_d, ren_d, 220.0, strict_pixel_gates=True)
            wn_ao = st_ao.get("_warnings", [])
            self.assertIsNotNone(st_ao["iris_vergence_error"])
            self.assertLess(st_ao["iris_vergence_error"], 0.15)
            self.assertFalse(any("[Iris_Gaze_Vergence]" in m for m in fl_ao + wn_ao), fl_ao + wn_ao)

            # 2) [M3] PBR/MToon soft-capped white limbal catchlights (sRGB 236 -> L* ~ 93.4) & darker exposure on bright iris
            bright_iris = (110, 218, 245)  # L* ~ 82.6
            _make_portrait(root / "ref_br.png", iris_rgb=bright_iris, catchlight_rgb=(255, 255, 255))
            _make_portrait(root / "ren_soft_cl.png", iris_rgb=bright_iris, catchlight_rgb=(236, 236, 236))
            _make_portrait(
                root / "ren_dark_exp_cl.png",
                skin_rgb=(232, 191, 163), iris_rgb=(100, 206, 232), catchlight_rgb=(228, 228, 228),
            )
            rrb, rfb, _ = load_rgb_fg_holefilled(str(root / "ref_br.png"))
            ref_br_d = crown_chin_align_front(rrb, rfb)
            for case_name in ("ren_soft_cl", "ren_dark_exp_cl"):
                with self.subTest(catchlight_exposure_case=case_name):
                    mrb, mfb, _ = load_rgb_fg_holefilled(str(root / f"{case_name}.png"))
                    ren_br_d = crown_chin_align_front(mrb, mfb, ref_d=ref_br_d)
                    st_cl, fl_cl = evaluate_front(ref_br_d, ren_br_d, 220.0, strict_pixel_gates=True)
                    wn_cl = st_cl.get("_warnings", [])
                    self.assertIsNotNone(st_cl["catchlight_drift_px"])
                    self.assertLess(st_cl["catchlight_drift_px"], 1.5)
                    self.assertFalse(any("[Catchlight_Center_Drift]" in m for m in fl_cl + wn_cl), fl_cl + wn_cl)
