"""Native regressions for C++17 on POSIX and Developer PowerShell on Windows."""

import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_avatar import inspect_model, run_preservation_audit
from qa_lib.gltf_io import load_glb, read_accessor


def workspace(parent):
    work = Path(parent)
    src = work / "src"
    shutil.copytree(ROOT / "assets/engine", src)
    shutil.copyfile(ROOT / "tests/engine_smoke.cpp", src / "main.cpp")
    skill = (ROOT / "SKILL.md").read_text(encoding="utf-8")
    cpp_blocks = re.findall(r"^ *```cpp\n(.*?)^ *```", skill, re.M | re.S)
    setup = next((b for b in cpp_blocks if "loadFromAnatomyJson" in b and "snapEyesFromHeadPack" in b), None)
    if setup is None:
        raise AssertionError("Stage 4 skeleton setup ```cpp``` block not found in SKILL.md")
    (src / "stage4.inc").write_text(setup, encoding="utf-8")
    (work / "build").mkdir()
    (work / "config").mkdir()
    (work / "config/anatomy.json").write_text('{"humanoid_joints_m":{"hips":[0,0.87,0]}}', encoding="utf-8")
    return work


def container_json(path):
    raw = path.read_bytes()
    magic, version, total, length, kind = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, total, kind) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError(f"Malformed container: {path}")
    return json.loads(raw[20:20 + length])


NATIVE = bool(shutil.which("cl") and os.getenv("INCLUDE")) if os.name == "nt" else bool(
    shutil.which(os.getenv("CXX", "c++")) and shutil.which(os.getenv("CC", "cc")))


@unittest.skipUnless(NATIVE, "requires a C++17 toolchain")
class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = workspace(tmp.name)
        if os.name == "posix":
            subprocess.run([os.getenv("CC", "cc"), "-c", "src/third_party/mikktspace.c",
                            "-o", "mikk.o"], cwd=cls.work, check=True, timeout=60)
            subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-pthread", "-DTEST_EXPORT",
                            "-I", "src", "src/main.cpp", "src/export_vrm.cpp", "mikk.o",
                            "-o", "probe.exe"], cwd=cls.work, check=True, timeout=240)
            return
        subprocess.run(["cl", "/nologo", "/utf-8", "/EHsc", "/std:c++17", "/DTEST_EXPORT",
                        "/I", "src", "src/main.cpp", "src/export_vrm.cpp", "src/third_party/mikktspace.c",
                        "/Fe:probe.exe"], cwd=cls.work, check=True, timeout=180)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.vrm, self.glb = self.out / "model.vrm", self.out / "model.glb"

    def probe(self, *args, expect=0):
        p = subprocess.run([self.work / "probe.exe", *args], cwd=self.out,
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, expect, p.stdout + p.stderr)

    def release_example(self, preload=None):
        guide = (ROOT / "references/config-schemas.md").read_text(encoding="utf-8")
        configs = self.out / "config"
        configs.mkdir()
        for name in ("anatomy", "springbones", "vrm_meta"):
            section = guide.split("config/" + name + ".json", 1)[1]
            block = section.split("```json", 1)[1].split("```", 1)[0]
            (configs / (name + ".json")).write_text(block, encoding="utf-8")
        if preload:
            (configs / "preload.json").write_text(json.dumps(preload), encoding="utf-8")
            self.probe("release", "config/preload.json")
        else:
            self.probe("release")
        return load_glb(self.vrm)

    def test_stage3a_bare_projection_and_source_lock(self):
        import numpy as np
        from PIL import Image
        from qa_lib.cv.face_priors import project_model, SIDES
        self.probe("bare")
        model = project_model(*load_glb(self.glb), .22, 1428., {"rows": {"jaw": 775, "lower_cheek": 690}})
        # A self-trace is a synthetic positive control, never a production reference.
        contours = {}
        for side in SIDES:
            m = model[side]["mask"]
            cols = np.flatnonzero(m.any(0))
            edge = [[int(x), int(np.flatnonzero(m[:,x])[i])] for i in (0,-1)
                    for x in (cols if i == 0 else cols[::-1])]
            contours[side] = dict(opening=(np.array(edge)/1024).tolist(),
                                  lash=(np.array(model[side]["lash"])/1024).tolist())
        for band, y in [("jaw",775),("lower_cheek",690)]:
            contours[band] = [[x/1024, y/1024] for x in model[band]]
        view = dict(contours=contours, crown_xy=[.5,200/1024], chin_xy=[.5,840/1024])
        (self.out/"anchors.json").write_text(json.dumps({"views":{"head_front":view}}))
        (self.out/"anatomy.json").write_text(json.dumps({"head_params_mm":{"chinY":1428.},
                                                       "head_height_crown_to_chin_m":.22}))
        img = self.out/"ref.png"
        Image.new("RGB", (1024,1024), "white").save(img)
        args = [sys.executable, "-B", ROOT/"scripts/check_face_priors.py", "--out-dir", "prior",
                "--reference", img, "--anchors", "anchors.json", "--anatomy", "anatomy.json"]
        subprocess.run([*args,"--prepare"], cwd=self.out, check=True)
        report = self.out/"prior/face_priors_report.json"
        self.assertEqual(json.loads(report.read_text())["status"],"REVIEW")
        cmd = [*args,"--model", self.glb]
        subprocess.run(cmd, cwd=self.out, check=True)
        self.assertEqual(json.loads(report.read_text())["status"],"PASS")
        self.assertTrue((self.out/"prior/face_prior_overlay.png").exists())
        Image.new("RGB", (1024,1024), "grey").save(img)
        self.assertEqual(subprocess.run(cmd, cwd=self.out).returncode,2)
        self.assertEqual(json.loads(report.read_text())["status"],"ERROR")

    def test_release_metadata_rename_is_not_rig_drift(self):
        doc, data = self.release_example()
        manifest = json.loads((ROOT / "engine_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["asset"]["generator"],
                         f"{manifest['skill_name']} {manifest['engine_version']}")
        previous = self.out / "stage6.vrm"
        old, old_data = load_glb(previous)
        self.assertNotEqual(old["nodes"][0]["name"], doc["nodes"][0]["name"])
        self.assertEqual(doc["nodes"][0]["name"], doc["extensions"]["VRMC_vrm"]["meta"]["name"])
        self.assertEqual(old_data, data)
        before = inspect_model(previous)
        after = inspect_model(self.vrm, gltf=doc, bin_data=data)
        self.assertEqual(run_preservation_audit(before, after, "all", stage=7), [])
        self.assertEqual(doc["nodes"][0]["name"], doc["extensions"]["VRMC_vrm"]["meta"]["name"])
        for stage, scope in ((6, "non-face"), (6, "all"), (7, "non-face"),
                             (7, "physics-only"), (7, "materials-only")):
            with self.subTest(stage=stage, scope=scope):
                self.assertTrue(run_preservation_audit(before, after, scope, stage=stage))

    def test_release_still_detects_real_skeleton_changes(self):
        doc, data = self.release_example()
        before = inspect_model(self.vrm)
        head = doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["head"]["node"]
        for index, key, value in ((0, "translation", [0, 0.01, 0]), (head, "name", "renamed"),
                                  (0, "name", "independent-root-change")):
            with self.subTest(index=index, key=key):
                node = doc["nodes"][index]
                original, node[key] = node[key], value
                after = inspect_model(self.vrm, gltf=doc, bin_data=data)
                node[key] = original
                self.assertTrue(run_preservation_audit(before, after, "all", stage=7))

    def test_release_metadata_only_edit_preserves_original_root(self):
        doc, data = self.release_example()
        before = inspect_model(self.vrm)
        doc["extensions"]["VRMC_vrm"]["meta"]["name"] = "New display name"
        after = inspect_model(self.vrm, gltf=doc, bin_data=data)
        self.assertEqual(run_preservation_audit(before, after, "all", stage=7), [])

    def test_release_hair_chains_drive_opposite_sides(self):
        doc, data = self.release_example()
        nodes = doc["nodes"]
        hair = next(n for n in nodes if n["name"] == "Hair_Dynamic")
        attrs = doc["meshes"][hair["mesh"]]["primitives"][0]["attributes"]
        slots = doc["skins"][hair["skin"]]["joints"]
        joints = read_accessor(doc, data, attrs["JOINTS_0"])
        weights = read_accessor(doc, data, attrs["WEIGHTS_0"])
        z = read_accessor(doc, data, attrs["POSITION"])[:, 2]
        for name, direction in (("Hair_Front_01", 1), ("Hair_Back_01", -1)):
            with self.subTest(name=name):
                index = next(i for i, n in enumerate(nodes) if n["name"] == name)
                influence = (weights * (joints == slots.index(index))).sum(axis=1)
                self.assertGreater(influence.sum(), 0.0)
                self.assertGreater(direction * nodes[index]["translation"][2], 0.0)
                self.assertGreater(direction * (influence * z).sum(), 0.0)

    def test_release_preserves_authored_spring_positions(self):
        doc, _ = self.release_example({"springs": [
            {"name": "Hair_Front_Center", "joints": [
                {"node": "Hair_Front_01", "offset_m": [0.01, 0.14, 0.09]},
                {"node": "Hair_Front_TipDummy", "offset_m": [0, -0.04, 0.01]}]},
            {"name": "Hair_Back_Center", "joints": [
                {"node": "Hair_Back_01", "world_pos_m": [0.02, 1.58, -0.08]},
                {"node": "Hair_Back_02", "offset_m": [0, -0.09, -0.03]},
                {"node": "Hair_Back_TipDummy", "offset_m": [0, -0.06, 0]}]},
            {"name": "Skirt_Back_Center", "joints": [{"node": "Skirt_01"}, {"node": "Skirt_Tip"}]},
            {"name": "HairFrontCenter", "joints": [{"node": "Custom_01"}, {"node": "Custom_Tip"}]},
        ]})
        loc = {n["name"]: n["translation"] for n in doc["nodes"] if "translation" in n}
        for name, expected in (("Hair_Front_01", [0.01, 0.14, 0.09]),
                               ("Hair_Front_TipDummy", [0, -0.04, 0.01]),
                               ("Hair_Back_01", [0.02, 0.14, -0.08]),
                               ("Hair_Back_02", [0, -0.09, -0.03]),
                               ("Skirt_01", [0, -0.045, -0.015]),
                               ("Custom_01", [0, -0.045, -0.015])):
            for actual, want in zip(loc[name], expected):
                self.assertAlmostEqual(actual, want)

    def test_stage4_uses_anatomy_and_snapped_eye_pivots_before_stage5(self):
        shutil.copytree(self.work / "config", self.out / "config")
        self.probe("stage4")
        doc = container_json(self.vrm)
        bones = doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
        self.assertEqual(len(bones), 54)
        self.assertAlmostEqual(doc["nodes"][bones["hips"]["node"]]["translation"][1], 0.87)
        self.assertAlmostEqual(doc["nodes"][bones["leftEye"]["node"]]["translation"][0], 0.035)
        self.assertEqual(container_json(self.glb)["skins"], doc["skins"])
        result = subprocess.run([sys.executable, "-B", ROOT / "scripts/audit_avatar.py", self.vrm, "--stage", "4"],
                                cwd=self.out, capture_output=True, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_unrigged_vrm_is_still_rejected(self):
        self.probe("unrigged", expect=1)
        self.assertFalse(list(self.out.iterdir()))

    def test_standalone_pbr_still_allows_unrigged_meshes(self):
        self.probe("pbr")
        self.assertNotIn("skins", container_json(self.glb))
        self.assertFalse(self.vrm.exists())

    def test_pair_replaces_both_and_matches_individual_writers(self):
        self.vrm.write_bytes(b"old vrm")
        self.glb.write_bytes(b"old glb")
        self.probe()
        self.assertEqual(set(self.out.iterdir()), {self.vrm, self.glb})
        self.probe("single")
        for path in (self.vrm, self.glb):
            self.assertEqual(path.read_bytes(), (self.out / ("single" + path.suffix)).read_bytes())

    @unittest.skipUnless(os.name == "nt", "Windows file sharing semantics")
    def test_locked_second_destination_rolls_back_first(self):
        self.glb.write_bytes(b"old glb")
        with self.glb.open("rb"):
            for old in (None, b"old vrm"):
                with self.subTest(old=old):
                    if old is not None:
                        self.vrm.write_bytes(old)
                    self.probe(expect=1)
                    self.assertEqual(self.vrm.read_bytes() if self.vrm.exists() else None, old)
                    self.assertEqual(self.glb.read_bytes(), b"old glb")
                    self.assertFalse(set(self.out.iterdir()) - {self.vrm, self.glb})

    def test_bad_second_parent_does_not_replace_first(self):
        self.vrm.write_bytes(b"old vrm")
        self.glb.write_bytes(b"not a directory")
        self.probe("pair", "model.glb/output.glb", expect=1)
        self.assertEqual(self.vrm.read_bytes(), b"old vrm")
        self.assertEqual(set(self.out.iterdir()), {self.vrm, self.glb})

    @unittest.skipUnless(os.name == "nt", "Windows file sharing semantics")
    def test_locked_first_destination_leaves_no_partial_files(self):
        self.vrm.write_bytes(b"old vrm")
        with self.vrm.open("rb"):
            self.probe(expect=1)
        self.assertEqual(self.vrm.read_bytes(), b"old vrm")
        self.assertEqual(set(self.out.iterdir()), {self.vrm})

    def test_same_destination_rejected(self):
        alias = "./MODEL.VRM" if os.name == "nt" else "./model.vrm"
        self.probe("pair", alias, expect=1)
        self.assertFalse(list(self.out.iterdir()))
        self.vrm.write_bytes(b"old vrm")
        self.probe("pair", alias, expect=1)
        self.assertEqual(self.vrm.read_bytes(), b"old vrm")


@unittest.skipUnless(os.name == "nt" and os.getenv("INCLUDE") and shutil.which("nvcc"), "requires MSVC and CUDA")
class BuildTests(unittest.TestCase):
    def test_reference_build_and_run(self):
        # Exercise the skill's own build block in a disposable avatar workspace.
        guide = (ROOT / "references/engine-and-cli.md").read_text(encoding="utf-8")
        ps_blocks = re.findall(r"^```powershell\n(.*?)^```", guide, re.M | re.S)
        recipe = next((b for b in ps_blocks if "clearance.cu" in b and "avatar_cuda.exe" in b), None)
        self.assertIsNotNone(recipe, "Reference Windows MSVC+CUDA ```powershell``` build block not found in engine-and-cli.md")
        with tempfile.TemporaryDirectory() as tmp:
            work = workspace(tmp)
            (work / "src/bake.cu").write_text(
                '#include "texture_bake.hpp"\n'
                'int bakeProbe() { avatar::tex_bake::AtlasCanvas c; c.init(16, 16); return c.isValid(); }\n',
                encoding="utf-8",
            )
            p = subprocess.run([shutil.which("pwsh") or "powershell", "-NoProfile", "-NonInteractive",
                                "-Command", recipe], cwd=work, capture_output=True, timeout=420)
            self.assertEqual(p.returncode, 0, (p.stdout + p.stderr).decode(errors="replace")[-4000:])
            for name in ("avatar_gen.exe", "avatar_cuda.exe"):
                subprocess.run([work / "build" / name, "stage4"], cwd=work, check=True, timeout=60)
            self.assertTrue((work / "build/clearance.csv").stat().st_size)
            self.assertTrue(container_json(work / "build/clay.glb")["meshes"])
            self.assertIn("VRMC_vrm", container_json(work / "model.vrm")["extensions"])
            self.assertNotIn("VRMC_vrm", container_json(work / "model.glb").get("extensions", {}))
