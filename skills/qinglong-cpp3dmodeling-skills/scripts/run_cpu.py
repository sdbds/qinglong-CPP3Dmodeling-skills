"""Build and run a stage driver without CUDA. No implicit fallback from a failed GPU run."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from qa_lib.reports import write_json


SKIP = {
    "status": "SKIPPED",
    "skipped": True,
    "backend": "cpu",
    "check": "cuda_static_clearance",
    "reason": "No CUDA inspection in the CPU profile.",
    "unmeasured": ["staticIntersections", "buriedPenetrations", "minOuterClearanceMm"],
}


def build(stage, binary):
    src = Path("src")
    files = ["src/main.cpp", "src/export_glb.cpp"]
    if stage >= 4:
        files.append("src/export_vrm.cpp")
        if stage == 4 or (src / "bake.cpp").is_file():
            files.append("src/bake.cpp")
    check_files = list(files)
    if stage >= 4:
        check_files.append("src/third_party/mikktspace.c")
    for name in check_files:
        if not Path(name).is_file():
            raise SystemExit(f"Missing {name}; provide the character's C++17 driver first.")

    with tempfile.TemporaryDirectory(dir="build") as tmp:
        if os.name == "nt":
            if stage >= 4:
                files.append("src/third_party/mikktspace.c")
            cmd = ["cl", "/nologo", "/std:c++17", "/EHsc", "/O2", "/utf-8",
                   "/DAVATAR_CPU_ONLY", "/Isrc", *files, "/Fo" + tmp.replace("\\", "/") + "/", "/Fe:" + str(binary)]
        else:
            cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-pthread",
                   "-DAVATAR_CPU_ONLY", "-Isrc", *files, "-o", str(binary)]
            if stage >= 4:
                obj = str(Path(tmp) / "mikktspace.o")
                subprocess.run([os.environ.get("CC", "cc"), "-O2", "-c",
                                "src/third_party/mikktspace.c", "-o", obj], check=True)
                png = subprocess.check_output(["pkg-config", "--cflags", "--libs", "libpng"], text=True)
                cmd.extend([obj, *shlex.split(png)])
            else:
                try:
                    png_proc = subprocess.run(
                        ["pkg-config", "--cflags", "--libs", "libpng"],
                        text=True, capture_output=True, check=False,
                    )
                    if png_proc.returncode == 0 and png_proc.stdout.strip():
                        cmd.extend(shlex.split(png_proc.stdout))
                except FileNotFoundError:
                    pass
        subprocess.run(cmd, check=True)


def check_reports(folder):
    # A skip must never hide an existing measurement or a failed CUDA gate.
    report = folder / "clearance.json"
    if report.exists() and json.loads(report.read_text(encoding="utf-8-sig")) != SKIP:
        raise SystemExit(f"Preserve {report}; use a separate CPU candidate.")
    gate = folder / "gate.json"
    data = json.loads(gate.read_text(encoding="utf-8-sig")) if gate.exists() else {}
    if not isinstance(data, dict):
        data = {}
    geom = data.get("geometry")
    measured = geom.get("assembled") if isinstance(geom, dict) else {}
    if not isinstance(measured, dict):
        measured = {}
    if ((folder / "clearance_report.json").exists() or data.get("clearanceFailures")
            or any(field in measured for field in SKIP["unmeasured"])):
        raise SystemExit(f"Existing clearance evidence in {folder}; use a separate CPU candidate.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=range(3, 9), required=True)
    parser.add_argument("driver_args", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    args = opts.driver_args
    if args[:1] == ["--"]:
        args = args[1:]
    folder = Path("build/qa") / f"stage{opts.stage}"
    inspect = opts.stage in (3, 4, 8)
    if inspect:
        check_reports(folder)
    binary = Path("build") / ("avatar_cpu.exe" if os.name == "nt" else "avatar_cpu")
    binary.parent.mkdir(exist_ok=True)
    build(opts.stage, binary)
    subprocess.run([str(binary), *args], check=True)
    if inspect:
        report = check_reports(folder)
        # The preview binds each report revision to the export it accompanied.
        write_json(report, SKIP)
        print(f"SKIPPED: CUDA static clearance ({report}). All other QA remains required.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode or 1) from exc
