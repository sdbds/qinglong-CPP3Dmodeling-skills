"""Exercise the CPU profile with only generated test artwork."""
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

from PIL import Image, ImageDraw, ImageStat


ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "scripts/run_cpu.py"
REVIEW = ROOT / "scripts/build_view_sheet.py"
NATIVE = bool(shutil.which("cl") and os.getenv("INCLUDE")) if os.name == "nt" else bool(
    shutil.which(os.getenv("CXX", "c++")) and shutil.which(os.getenv("CC", "cc")))


def make_project(work):
    src = work / "src"
    shutil.copytree(ROOT / "assets/engine", src)
    shutil.copyfile(ROOT / "tests/cpu_bake.cpp", src / "bake.cpp")
    (src / "main.cpp").write_text(
        '#include "subdiv.hpp"\n'
        '#ifndef AVATAR_CPU_ONLY\n#error Expected CPU profile\n#endif\n'
        '#ifdef BAKE_TEST\nvoid bake();\n#endif\n'
        'int main(int argc, char**) {\n'
        '    if (argc != 2) return 9;\n'
        '#ifdef BAKE_TEST\n    bake();\n#else\n'
        '    avatar::Mesh body{"Body"};\n'
        '    avatar::quadEllipsoid(body, {0, 150, 0}, {90, 150, 80}, 2);\n'
        '    avatar::writeGLB("build/stage3_assembled.glb", {body});\n'
        '#endif\n}\n', encoding="utf-8")
    (work / "views").mkdir()
    image = Image.new("RGBA", (128, 128))
    ImageDraw.Draw(image).rectangle((16, 10, 112, 118), fill=(215, 58, 35, 255))
    for part in ("head", "body"):
        for side in ("front", "left", "right", "back"):
            image.save(work / "views" / f"{part}_{side}.png")


class CpuTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="avatar cpu ")
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        make_project(self.work)

    def run_tool(self, script, *args, expect=0, env=None):
        result = subprocess.run([sys.executable, "-B", script, *args], cwd=self.work,
                                env=env, text=True, capture_output=True, timeout=300)
        self.assertEqual(result.returncode, expect, (result.stdout + result.stderr)[-3500:])

    def test_view_sheet_and_missing_view(self):
        self.run_tool(REVIEW)
        sheet = self.work / "views/stage2_8views_review.png"
        with Image.open(sheet) as image:
            self.assertGreater(image.width, image.height)
        before = sheet.read_bytes()
        (self.work / "views/body_back.png").unlink()
        self.run_tool(REVIEW, expect=1)
        self.assertEqual(sheet.read_bytes(), before)

    def test_cpu_does_not_overwrite_cuda_evidence(self):
        folder = self.work / "build/qa/stage3"
        folder.mkdir(parents=True)
        measured = folder / "clearance.json"
        measured.write_text('{"status":"FAIL","staticIntersections":3}', encoding="utf-8")
        self.run_tool(CPU, "--stage", "3", expect=1)
        self.assertEqual(json.loads(measured.read_text())["staticIntersections"], 3)

    def _build_stage3_and_stage4(self):
        build = self.work / "build"
        self.run_tool(CPU, "--stage", "3", "--", "clay")
        self.assertEqual((build / "stage3_assembled.glb").read_bytes()[:4], b"glTF")
        skip = build / "qa/stage3/clearance.json"
        os.utime(skip, (1_600_000_000, 1_600_000_000))
        self.run_tool(CPU, "--stage", "3", "--", "clay")
        self.assertGreaterEqual(skip.stat().st_mtime_ns, (build / "stage3_assembled.glb").stat().st_mtime_ns)
        main = self.work / "src/main.cpp"
        main.write_text("#define BAKE_TEST\n" + main.read_text(), encoding="utf-8")
        self.run_tool(CPU, "--stage", "4", "--", "bake")
        return build

    @unittest.skipUnless(NATIVE, "requires a C++17 toolchain")
    def test_clay_bake_and_dual_export(self):
        build = self._build_stage3_and_stage4()
        for stage in (3, 4):
            folder = build / "qa" / f"stage{stage}"
            skipped = json.loads((folder / "clearance.json").read_text())
            self.assertTrue(skipped["skipped"])
            self.assertEqual(skipped["status"], "SKIPPED")
            self.assertNotIn("staticIntersections", skipped)
            self.assertFalse((folder / "gate.json").exists())
        for suffix in ("BaseColor", "Shade", "Normal", "ORM", "OutlineMask"):
            with Image.open(build / f"Body_{suffix}.png") as image:
                self.assertEqual(image.size, (128, 128))
                if suffix == "BaseColor":
                    r, g, b = image.getpixel((64, 64))[:3]
                    self.assertGreater(r, 2 * max(g, b))
        for ext in ("vrm", "glb"):
            raw = (build / f"stage4_assembled.{ext}").read_bytes()
            self.assertEqual(raw[:4], b"glTF")
            size, = struct.unpack_from("<I", raw, 12)
            doc = json.loads(raw[20:20 + size])
            self.assertTrue(doc["images"])
            self.assertEqual("VRMC_vrm" in doc.get("extensionsUsed", []), ext == "vrm")

    @unittest.skipUnless(NATIVE, "requires a C++17 toolchain")
    def test_multithread_byte_determinism(self):
        main = self.work / "src/main.cpp"
        main.write_text("#define BAKE_TEST\n" + main.read_text(encoding="utf-8"), encoding="utf-8")
        # Build the stage 4 CPU bake harness once via run_cpu.py.
        self.run_tool(CPU, "--stage", "4", "--", "bake",
                      env={**os.environ, "AVATAR_THREADS": "1"})
        binary = (self.work / "build" / ("avatar_cpu.exe" if os.name == "nt" else "avatar_cpu")).resolve()
        digests = {}
        for threads in ("1", "4"):
            out_dir = self.work / f"det_t{threads}"
            shutil.copytree(self.work / "views", out_dir / "views")
            (out_dir / "build").mkdir()
            res = subprocess.run([str(binary), "bake"], cwd=out_dir,
                                 env={**os.environ, "AVATAR_THREADS": threads},
                                 text=True, capture_output=True, timeout=180)
            self.assertEqual(res.returncode, 0, (res.stdout + res.stderr)[-3500:])
            digests[threads] = {
                ext: hashlib.sha256((out_dir / "build" / f"stage4_assembled.{ext}").read_bytes()).hexdigest()
                for ext in ("vrm", "glb")
            }
        self.assertEqual(digests["1"]["vrm"], digests["4"]["vrm"])
        self.assertEqual(digests["1"]["glb"], digests["4"]["glb"])

    @unittest.skipUnless(NATIVE and os.environ.get("AVATAR_HEADLESS_TOOLS"),
                         "requires a C++17 toolchain and AVATAR_HEADLESS_TOOLS")
    def test_headless_verify_and_offline_preview(self):
        # Optional end-to-end check against an explicitly prepared production tools folder.
        build = self._build_stage3_and_stage4()
        tools = Path(os.environ["AVATAR_HEADLESS_TOOLS"]).resolve()
        for stage, mode, ext in ((3, "clay,ortho", "glb"), (4, "stage4", "vrm")):
            out = build / "qa" / f"stage{stage}"
            model = build / f"stage{stage}_assembled.{ext}"
            subprocess.run(["node", tools / "verify_avatar.mjs", model, "--mode", mode,
                            "--out", out, "--channel", "auto" if os.name == "nt" else "chromium", "--software"],
                           cwd=self.work, check=True, timeout=300)
            report = json.loads((out / "verify_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertIn("swiftshader", report["softwareRenderer"].lower())
            self.assertFalse(report["gltfValidator"]["skipped"])
            self.assertEqual(report["gltfValidator"]["reportPath"],
                             (out / "gltf_validator.json").relative_to(self.work).as_posix())
            if stage == 3:
                evidence = report["clayNormals"]
                self.assertEqual(evidence["modelSha256"], hashlib.sha256(model.read_bytes()).hexdigest())
                self.assertEqual(len(evidence["views"]), 4)
                for view, digest in evidence["views"].items():
                    self.assertTrue(view.startswith("head_"))
                    normal = out / "normals" / f"{view}.png"
                    self.assertEqual(hashlib.sha256(normal.read_bytes()).hexdigest(), digest)
                    with Image.open(normal) as image:
                        self.assertEqual(image.size, (1024, 1024))
                        # The center of the 0.30 m test ellipsoid faces each head camera, not a world-space axis.
                        r, g, b = image.getpixel((512, 512))[:3]
                        self.assertTrue(abs(r - 128) < 12 and abs(g - 128) < 12 and b > 248)
            images = list(out.glob("*.png"))
            self.assertTrue(images)
            for picture in images:
                with Image.open(picture) as image:
                    self.assertGreater(max(ImageStat.Stat(image.convert("RGB")).stddev), 1)
        subprocess.run(["node", tools / "build_preview.mjs", model, "views/offline.html"],
                       cwd=self.work, check=True, timeout=60)
        offline = (self.work / "views/offline.html").read_text(encoding="utf-8")
        self.assertNotIn(self.work.as_posix(), offline)
        self.assertNotIn(tools.as_posix(), offline)
        # A file in place of the output directory must not expose a host stack trace.
        blocked = subprocess.run(["node", tools / "verify_avatar.mjs", model, "--out", model],
                                 cwd=self.work, text=True, capture_output=True, timeout=30)
        self.assertEqual(blocked.returncode, 1)
        self.assertIn(model.name, blocked.stderr)
        self.assertNotIn(str(self.work), blocked.stderr)
        self.assertNotIn(tools.as_posix(), blocked.stderr)
