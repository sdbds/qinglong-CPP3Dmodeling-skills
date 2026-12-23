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
CUDA_NATIVE = NATIVE and bool(shutil.which("nvcc"))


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

    def test_normal_patch_changes_only_selected_positions_and_is_transactional(self):
        self.probe("cage")
        raw = (self.out / "cage.json").read_text(encoding="utf-8")
        face, coat, eye = json.loads(raw)["meshes"]
        def movable(mesh):
            return next(i for i in range(len(mesh["xyz_mm"])) if i not in mesh["pins"])
        a, b = movable(face), movable(coat)
        patch = {"status": "REVIEW", "cage": raw, "offsets_mm": {
            "Face": [[a, .001, 0, 0]], "Coat": [[b, 0, 0, .05]], "Eye_L": []}}
        def run(mode, expect=0):
            (self.out / "patch.json").write_text(json.dumps(patch), encoding="utf-8")
            self.probe(mode, expect=expect)
        run("cage-select")
        updated = json.loads((self.out / "after.json").read_text(encoding="utf-8"))["meshes"]
        self.assertEqual(updated[0], face)
        self.assertEqual(updated[2], eye)
        self.assertEqual(updated[1]["quads"], coat["quads"])
        self.assertAlmostEqual(updated[1]["xyz_mm"][b][2], coat["xyz_mm"][b][2]+.05)
        run("cage-stale", 1)
        for bad in ([[5, .1, 0, 0]], [[b, 3, 0, 0]], [[b, .1, 0, 0]]*2, [[-1, .1, 0, 0]]):
            patch["offsets_mm"]["Coat"] = bad
            run("cage-apply", 1)
        patch["offsets_mm"]["Coat"] = []
        patch["offsets_mm"]["Eye_L"] = [[0, .01, 0, 0]]
        run("cage-apply", 1)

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


@unittest.skipUnless(NATIVE, "requires a C++17 toolchain")
class CpuBvhTests(unittest.TestCase):
    def test_cpu_bvh_exact_parity_and_refit(self):
        driver = r'''
#include "cpu_bvh.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace avatar;
namespace bvh_ns = avatar::cpu_bvh;
using bvh_ns::CpuBvh;
using bvh_ns::Hit;
using bvh_ns::LinearNode;
using bvh_ns::Ray;
using BvhTri = bvh_ns::Tri;

static Hit bruteForceClosest(const std::vector<BvhTri>& tris, const Ray& r,
                             double tMin = 1e-9, double tMax = 1e30) {
    Hit best{};
    double curTMax = tMax;
    for (size_t i = 0; i < tris.size(); ++i) {
        double t = 0.0, u = 0.0, v = 0.0;
        if (bvh_ns::detail::intersectTriMT(tris[i], r, tMin, curTMax, t, u, v)) {
            const int32_t idx = static_cast<int32_t>(i);
            if (t < best.t || (t == best.t && (best.triIndex < 0 || idx < best.triIndex))) {
                best.t = t;
                best.u = u;
                best.v = v;
                best.triIndex = idx;
                best.id = tris[i].id;
                curTMax = t;
            }
        }
    }
    return best;
}

static Hit traceLinearClosest(const CpuBvh& bvh, const std::vector<LinearNode>& nodes,
                              const Ray& r, double tMin = 1e-9, double tMax = 1e30) {
    Hit best{};
    if (nodes.empty() || bvh.empty()) return best;
    const float ox = static_cast<float>(r.origin.x);
    const float oy = static_cast<float>(r.origin.y);
    const float oz = static_cast<float>(r.origin.z);
    const float ix = bvh_ns::detail::safeInvDirF(r.dir.x);
    const float iy = bvh_ns::detail::safeInvDirF(r.dir.y);
    const float iz = bvh_ns::detail::safeInvDirF(r.dir.z);
    const float tMinF = bvh_ns::detail::conservativeTMinF(tMin);
    double curTMax = tMax;
    float curTMaxF = bvh_ns::detail::conservativeTMaxF(curTMax);
    const auto& tris = bvh.tris();
    const auto& origIdx = bvh.originalIndices();

    int32_t idx = 0;
    const int32_t total = static_cast<int32_t>(nodes.size());
    while (idx >= 0 && idx < total) {
        const LinearNode& n = nodes[static_cast<size_t>(idx)];
        const float tx0 = (n.bMin[0] - ox) * ix, tx1 = (n.bMax[0] - ox) * ix;
        const float ty0 = (n.bMin[1] - oy) * iy, ty1 = (n.bMax[1] - oy) * iy;
        const float tz0 = (n.bMin[2] - oz) * iz, tz1 = (n.bMax[2] - oz) * iz;
        float tn = (std::max)(tMinF, (std::min)(tx0, tx1));
        tn = (std::max)(tn, (std::min)(ty0, ty1));
        tn = (std::max)(tn, (std::min)(tz0, tz1));
        float tf = (std::min)(curTMaxF, (std::max)(tx0, tx1));
        tf = (std::min)(tf, (std::max)(ty0, ty1));
        tf = (std::min)(tf, (std::max)(tz0, tz1));
        if (tn > tf) {
            idx = n.missIndex;
            continue;
        }
        if (n.triCount > 0) {
            const size_t beg = static_cast<size_t>(n.triStart);
            const size_t end = beg + static_cast<size_t>(n.triCount);
            for (size_t ti = beg; ti < end; ++ti) {
                double t = 0.0, u = 0.0, v = 0.0;
                if (bvh_ns::detail::intersectTriMT(tris[ti], r, tMin, curTMax, t, u, v)) {
                    const int32_t oi = origIdx[ti];
                    if (t < best.t || (t == best.t && (best.triIndex < 0 || oi < best.triIndex))) {
                        best.t = t;
                        best.u = u;
                        best.v = v;
                        best.triIndex = oi;
                        best.id = tris[ti].id;
                        curTMax = t;
                        curTMaxF = bvh_ns::detail::conservativeTMaxF(curTMax);
                    }
                }
            }
            idx = n.missIndex;
        } else {
            idx = idx + 1;
        }
    }
    return best;
}

static std::vector<BvhTri> reconstructOriginalTris(const CpuBvh& bvh) {
    std::vector<BvhTri> orig(bvh.triangleCount());
    const auto& tris = bvh.tris();
    const auto& idx = bvh.originalIndices();
    for (size_t i = 0; i < tris.size(); ++i) {
        orig[static_cast<size_t>(idx[i])] = tris[i];
    }
    return orig;
}

static bool verifyRays(const CpuBvh& bvh, const std::vector<BvhTri>& origTris,
                       const std::vector<Ray>& rays, const char* label) {
    const auto lin = bvh.linearNodes();
    if (lin.empty()) {
        std::cerr << label << ": linearNodes() empty\n";
        return false;
    }
    int hits = 0;
    for (size_t ri = 0; ri < rays.size(); ++ri) {
        const Ray& r = rays[ri];
        const Hit bf = bruteForceClosest(origTris, r);
        const Hit bh = bvh.traceClosest(r);
        const Hit lh = traceLinearClosest(bvh, lin, r);
        const bool any = bvh.traceAny(r);
        if (bh.hit() != bf.hit() || bh.triIndex != bf.triIndex ||
            (bf.hit() && std::abs(bh.t - bf.t) > 1e-12)) {
            std::cerr << label << " ray " << ri << ": traceClosest mismatch bf=("
                      << bf.triIndex << "," << bf.t << ") bvh=("
                      << bh.triIndex << "," << bh.t << ")\n";
            return false;
        }
        if (any != bf.hit()) {
            std::cerr << label << " ray " << ri << ": traceAny mismatch\n";
            return false;
        }
        if (lh.hit() != bf.hit() || lh.triIndex != bf.triIndex ||
            (bf.hit() && std::abs(lh.t - bf.t) > 1e-12)) {
            std::cerr << label << " ray " << ri << ": linearNodes mismatch\n";
            return false;
        }
        if (bf.hit()) ++hits;
    }
    if (hits < 50) {
        std::cerr << label << ": expected >= 50 ray hits, got " << hits << "\n";
        return false;
    }
    return true;
}

int main() {
    // 1. Empty mesh
    {
        Mesh emptyMesh{"Empty"};
        CpuBvh emptyBvh = CpuBvh::fromMesh(emptyMesh);
        Ray r{{0, 0, -10}, {0, 0, 1}};
        if (!emptyBvh.empty() || emptyBvh.triangleCount() != 0 ||
            !emptyBvh.linearNodes().empty() ||
            emptyBvh.traceClosest(r).hit() || emptyBvh.traceAny(r)) {
            std::cerr << "Empty mesh check failed\n";
            return 1;
        }
    }

    // 2. Degenerate & coincident triangles (deterministic lowest triIndex tie-breaking)
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<BvhTri> degTris = {
            BvhTri{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, 1},          // zero-area
            BvhTri{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, 2},          // collinear
            BvhTri{{0, 0, 10}, {2, 0, 10}, {0, 2, 10}, 10},      // coincident #1 (origIdx=2)
            BvhTri{{0, 0, 10}, {2, 0, 10}, {0, 2, 10}, 20},      // coincident #2 (origIdx=3)
            BvhTri{{qnan, 0, 5}, {1, 0, 5}, {0, 1, 5}, 30},      // non-finite vertex
        };
        CpuBvh degBvh;
        degBvh.build(degTris);
        Ray r{{0.25, 0.25, 0.0}, {0.0, 0.0, 1.0}};
        const Hit h = degBvh.traceClosest(r);
        if (!h.hit() || h.triIndex != 2 || h.id != 10 || std::abs(h.t - 10.0) > 1e-12 ||
            !degBvh.traceAny(r)) {
            std::cerr << "Degenerate/coincident check failed: tri=" << h.triIndex
                      << " id=" << h.id << " t=" << h.t << "\n";
            return 2;
        }
    }

    // 3. quadEllipsoid mesh + 256 deterministic pseudo-random & axis-aligned rays
    Mesh ell{"Ellipsoid"};
    quadEllipsoid(ell, {0.0, 100.0, 0.0}, {45.0, 70.0, 35.0}, 3);
    CpuBvh bvh = CpuBvh::fromMesh(ell);
    if (bvh.empty() || bvh.triangleCount() != ell.faces.size() * 2) {
        std::cerr << "quadEllipsoid build count mismatch\n";
        return 3;
    }

    std::mt19937_64 rng(0xB417C0DE2026ULL);
    std::uniform_real_distribution<double> u01(-1.0, 1.0);
    auto makeRays = [&](const V& center) {
        std::vector<Ray> rays;
        rays.reserve(256);
        // 6 axis-aligned rays testing zero-component safeInvDirF
        rays.push_back({center + V{0, 0, -200}, {0, 0, 1}});
        rays.push_back({center + V{0, 0,  200}, {0, 0, -1}});
        rays.push_back({center + V{-200, 0, 0}, {1, 0, 0}});
        rays.push_back({center + V{ 200, 0, 0}, {-1, 0, 0}});
        rays.push_back({center + V{0, -200, 0}, {0, 1, 0}});
        rays.push_back({center + V{0,  200, 0}, {0, -1, 0}});
        for (int i = 0; i < 200; ++i) {
            V o = center + V{u01(rng) * 160.0, u01(rng) * 160.0, u01(rng) * 160.0};
            V target = center + V{u01(rng) * 70.0, u01(rng) * 90.0, u01(rng) * 70.0};
            V d = unit(target - o);
            if (mag2(d) < 1e-12) d = {0, 0, 1};
            rays.push_back({o, d});
        }
        for (int i = 0; i < 50; ++i) {
            V o = center + V{u01(rng) * 20.0, u01(rng) * 30.0, u01(rng) * 15.0};
            V d = unit(V{u01(rng), u01(rng), u01(rng)});
            if (mag2(d) < 1e-12) d = {1, 0, 0};
            rays.push_back({o, d});
        }
        return rays;
    };

    if (!verifyRays(bvh, reconstructOriginalTris(bvh), makeRays({0.0, 100.0, 0.0}), "initial")) {
        return 4;
    }

    // 4. In-place mesh deformation + refit(mesh)
    for (auto& p : ell.p) {
        p.x = p.x * 1.25 + 30.0;
        p.y = p.y * 0.85 + 12.0 * std::sin(p.x * 0.04);
        p.z = p.z * 1.15 - 15.0;
    }
    bvh.refit(ell);
    if (!verifyRays(bvh, reconstructOriginalTris(bvh), makeRays({30.0, 85.0, -15.0}), "refit_mesh")) {
        return 5;
    }

    // 5. Direct in-place tris() mutation + refit()
    for (auto& tri : bvh.tris()) {
        tri.a += V{-40.0, 20.0, 25.0};
        tri.b += V{-40.0, 20.0, 25.0};
        tri.c += V{-40.0, 20.0, 25.0};
    }
    bvh.refit();
    if (!verifyRays(bvh, reconstructOriginalTris(bvh), makeRays({-10.0, 105.0, 10.0}), "refit_inplace")) {
        return 6;
    }
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            src = ROOT / "assets/engine"
            (work / "bvh_test.cpp").write_text(driver, encoding="utf-8")
            exe = work / ("bvh_test.exe" if os.name == "nt" else "bvh_test")
            if os.name == "nt":
                cmd = ["cl", "/nologo", "/utf-8", "/EHsc", "/O2", "/std:c++17",
                       "/I", str(src), "bvh_test.cpp", f"/Fe:{exe.name}"]
            else:
                cmd = [os.getenv("CXX", "c++"), "-std=c++17", "-O2",
                       "-I", str(src), "bvh_test.cpp", "-o", exe.name]
            comp = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=60)
            self.assertEqual(comp.returncode, 0, comp.stdout + comp.stderr)
            run = subprocess.run([str(exe)], cwd=work, capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


@unittest.skipUnless(CUDA_NATIVE, "requires C++17 toolchain and CUDA (nvcc)")
class CudaSkinningParityTests(unittest.TestCase):
    def test_cpu_vs_cuda_skinning_parity(self):
        driver = r'''
#include "skinning.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace avatar;
using namespace avatar::skinning;

int main() {
    auto skel = skeleton_template::makeDefaultSkeleton();
    const int numJoints = int(skel.joints.size());

    // Two synthetic quadEllipsoid shells (1538 verts each -> nSrc*nDst >= 2M GPU crossover).
    Mesh src{"RefBody"};
    quadEllipsoid(src, {0.0, 960.0, 0.0}, {160.0, 320.0, 120.0}, 16);
    Mesh dst{"TargetGarment"};
    quadEllipsoid(dst, {2.5, 961.5, -1.5}, {168.0, 326.0, 127.0}, 16);

    const MeshSkin srcSkin = skinBodyAnatomical(src, skel);
    SurfaceWeightCache cache(src, srcSkin, numJoints, 18.0);
    if (!cache.hasGpuUpload()) {
        std::cerr << "No CUDA GPU device available\n";
        return 77;
    }

    const MeshSkin cpuSkin = cache.transferTo(dst, 4, 18.0, /*forceCpu=*/true);
    const MeshSkin gpuSkin = cache.transferTo(dst, 4, 18.0, /*forceCpu=*/false);

    // Also exercise transferWeightsWithGpuRefCUDA directly to guarantee zero silent CPU fallback.
    const int nSrc = src.num();
    const int nDst = dst.num();
    std::vector<float> srcPos(size_t(nSrc) * 3u), srcW(size_t(nSrc) * 4u);
    std::vector<uint16_t> srcJ(size_t(nSrc) * 4u);
    for (int i = 0; i < nSrc; ++i) {
        srcPos[size_t(i) * 3u + 0u] = float(src.p[size_t(i)].x);
        srcPos[size_t(i) * 3u + 1u] = float(src.p[size_t(i)].y);
        srcPos[size_t(i) * 3u + 2u] = float(src.p[size_t(i)].z);
        for (int c = 0; c < 4; ++c) {
            srcJ[size_t(i) * 4u + size_t(c)] = srcSkin.verts[size_t(i)].joints[size_t(c)];
            srcW[size_t(i) * 4u + size_t(c)] = srcSkin.verts[size_t(i)].weights[size_t(c)];
        }
    }
    std::vector<float> dstPos(size_t(nDst) * 3u), outW(size_t(nDst) * 4u);
    std::vector<uint16_t> outJ(size_t(nDst) * 4u);
    for (int i = 0; i < nDst; ++i) {
        dstPos[size_t(i) * 3u + 0u] = float(dst.p[size_t(i)].x);
        dstPos[size_t(i) * 3u + 1u] = float(dst.p[size_t(i)].y);
        dstPos[size_t(i) * 3u + 2u] = float(dst.p[size_t(i)].z);
    }

    auto* handle = createGpuReferenceSurfaceCUDA(srcPos.data(), srcJ.data(), srcW.data(), nSrc, numJoints);
    if (!handle) {
        std::cerr << "createGpuReferenceSurfaceCUDA returned null\n";
        return 2;
    }
    const bool ok = transferWeightsWithGpuRefCUDA(handle, dstPos.data(), nDst, 4, 18.0f, outJ.data(), outW.data());
    destroyGpuReferenceSurfaceCUDA(handle);
    if (!ok) {
        std::cerr << "transferWeightsWithGpuRefCUDA failed\n";
        return 3;
    }

    double maxAbsDiff = 0.0;
    double sumAbsDiff = 0.0;
    int domMismatch = 0;
    std::vector<double> cpuDense(size_t(numJoints), 0.0);
    std::vector<double> gpuDense(size_t(numJoints), 0.0);
    for (int i = 0; i < nDst; ++i) {
        std::fill(cpuDense.begin(), cpuDense.end(), 0.0);
        std::fill(gpuDense.begin(), gpuDense.end(), 0.0);
        const auto& cv = cpuSkin.verts[size_t(i)];
        const auto& gv = gpuSkin.verts[size_t(i)];
        float sumC = 0.0f, sumG = 0.0f;
        for (int c = 0; c < 4; ++c) {
            cpuDense[cv.joints[size_t(c)]] += double(cv.weights[size_t(c)]);
            gpuDense[outJ[size_t(i) * 4u + size_t(c)]] += double(outW[size_t(i) * 4u + size_t(c)]);
            sumC += cv.weights[size_t(c)];
            sumG += outW[size_t(i) * 4u + size_t(c)];
            if (gv.joints[size_t(c)] != outJ[size_t(i) * 4u + size_t(c)] ||
                std::abs(gv.weights[size_t(c)] - outW[size_t(i) * 4u + size_t(c)]) > 1e-6f) {
                std::cerr << "SurfaceWeightCache GPU path diverged from direct CUDA call at v=" << i << "\n";
                return 4;
            }
        }
        if (std::abs(sumC - 1.0f) > 1e-5f || std::abs(sumG - 1.0f) > 1e-5f) {
            std::cerr << "Unnormalized weights at v=" << i << " sumC=" << sumC << " sumG=" << sumG << "\n";
            return 5;
        }
        if (cv.joints[0] != outJ[size_t(i) * 4u + 0u]) ++domMismatch;
        for (int j = 0; j < numJoints; ++j) {
            const double d = std::abs(cpuDense[size_t(j)] - gpuDense[size_t(j)]);
            if (d > maxAbsDiff) maxAbsDiff = d;
            sumAbsDiff += d;
        }
    }

    const double mae = sumAbsDiff / double(size_t(nDst) * size_t(numJoints));
    releaseThreadLocalSkinBuffersCUDA();
    if (maxAbsDiff > 1e-4 || mae > 1e-5 || domMismatch > 0) {
        std::cerr << "CPU vs CUDA skinning parity failed: maxAbsDiff=" << maxAbsDiff
                  << " mae=" << mae << " domMismatch=" << domMismatch << "\n";
        return 6;
    }
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            src = ROOT / "assets/engine"
            (work / "skin_parity.cpp").write_text(driver, encoding="utf-8")
            obj = work / ("skinning.obj" if os.name == "nt" else "skinning.o")
            exe = work / ("skin_parity.exe" if os.name == "nt" else "skin_parity")
            nvcc_cmd = ["nvcc", "-std=c++17", "-O2", "-I", str(src)]
            if os.name == "nt":
                nvcc_cmd.extend(["-Xcompiler", "/W3 /utf-8"])
            nvcc_cmd.extend(["-c", str(src / "skinning.cu"), "-o", str(obj)])
            c1 = subprocess.run(nvcc_cmd, cwd=work, capture_output=True, text=True, timeout=90)
            self.assertEqual(c1.returncode, 0, c1.stdout + c1.stderr)
            if os.name == "nt":
                cuda_root = Path(os.environ.get("CUDA_PATH") or Path(shutil.which("nvcc")).resolve().parents[1])
                cuda_lib = cuda_root / "lib/x64"
                c2_cmd = ["cl", "/nologo", "/utf-8", "/EHsc", "/O2", "/std:c++17",
                          "/DAVATAR_USE_SKINNING_CUDA", "/I", str(src),
                          "skin_parity.cpp", str(obj), f"/Fe:{exe.name}",
                          "/link", f"/LIBPATH:{cuda_lib}", "cudart.lib"]
            else:
                cuda_root = Path(os.environ.get("CUDA_PATH") or Path(shutil.which("nvcc")).resolve().parents[1])
                cuda_lib = cuda_root / "lib64"
                c2_cmd = [os.getenv("CXX", "c++"), "-std=c++17", "-O2", "-pthread",
                          "-DAVATAR_USE_SKINNING_CUDA", "-I", str(src),
                          "skin_parity.cpp", str(obj), f"-L{cuda_lib}", "-lcudart", "-o", exe.name]
            c2 = subprocess.run(c2_cmd, cwd=work, capture_output=True, text=True, timeout=60)
            self.assertEqual(c2.returncode, 0, c2.stdout + c2.stderr)
            run = subprocess.run([str(exe)], cwd=work, capture_output=True, text=True, timeout=30)
            if run.returncode == 77:
                self.skipTest("no CUDA GPU device available")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
