# CPU production and headless QA

Use this profile on a Linux server without a display or GPU, on macOS, or for an explicit Windows CPU build. It is not an automatic recovery mode for a failed CUDA check. The regular Windows + CUDA workflow is unchanged.

## Prepare a new workspace

Use an unprivileged account. The following commands assume the skill has been copied into the user skills folder. For a checkout, set `SKILL` to the absolute path of `skills/qinglong-cpp3dmodeling-skills` instead.

- **Linux**: install Node.js 22+ with npm. On Ubuntu 22.04/24.04 or Debian, have the administrator install `build-essential pkg-config libpng-dev curl ca-certificates tar gzip`. Use a UTF-8 locale and a writable user home, temporary directory and workspace. No X server, desktop, NVIDIA driver or CUDA toolkit is needed.
- **macOS**: install Xcode Command Line Tools (`xcode-select --install`) and Node.js 22+ with npm. For example, use Homebrew for `libpng` and `pkgconf`. Check `pkg-config --modversion libpng` (1.6+) and `c++ --version`. The POSIX path targets Intel and Apple Silicon; macOS has not been tested on the Linux validation host.
- **Windows CPU**: use x64 Developer PowerShell with MSVC, Windows SDK, Node.js 22+ and Edge/Chrome. Follow the normal Windows uv and tool-copy setup, omit CUDA, and invoke the same Python CPU driver below. Windows keeps WIC for PNGs.

Linux and macOS, from a shell:

```sh
SKILL="$HOME/.agents/skills/qinglong-cpp3dmodeling-skills"
WORK="$HOME/avatar-cpu"
sh "$SKILL/setup-cpu.sh" "$WORK"
cd "$WORK"
. .venv/bin/activate
export AVATAR_SOFTWARE_RENDERING=1
```

On a minimal Linux installation, use `sh "$SKILL/setup-cpu.sh" --with-deps "$WORK"` **instead** if authorized to install the system libraries for [Playwright Chromium](https://playwright.dev/docs/browsers). This optional step can prompt for sudo. Without that option the script does not request elevation. Run the script as the account that will perform QA. Do not use the viewer as an installer.

The script requires a **new** workspace. It copies the C++17 engine to `src/` and the checks to `tools/`, provisions uv and a project-local Python 3.11 environment with NumPy, Pillow 13.0.0 and SciPy, installs production Node dependencies and the matching Chromium headless shell, then runs the CPU smoke suite. Tests use disposable synthetic artwork; they leave no example character or approval in your workspace. On first setup, allow network access to the Astral releases, Python distributions, Python and npm registries, and Playwright's browser downloads. For offline execution, retain the same environment and browser cache.

`sh "$SKILL/setup-uv.sh" "$WORK"` prepares **only Python QA** in an existing directory. It reuses uv when available; otherwise it verifies the SHA-256 of the pinned [uv 0.10.10](https://github.com/astral-sh/uv/releases/tag/0.10.10) archive before extracting uv into user data. It does not edit shell profiles. It will not replace an unmanaged environment. On an existing production project, compare customized files before syncing tools or sources. Do not overwrite the project with the bootstrap script.

If only Chromium libraries were missing, have the administrator run the dependency step for the installed version, then retry the browser install and tests without recreating the project:

```sh
cd "$WORK"
tools/node_modules/.bin/playwright-core install-deps chromium
tools/node_modules/.bin/playwright-core install chromium --only-shell
AVATAR_HEADLESS_TOOLS="$PWD/tools" .venv/bin/python -B -m unittest discover -s "$SKILL/tests" -p test_cpu.py -v
```

For later sessions reactivate `.venv` and export `AVATAR_SOFTWARE_RENDERING=1` in the same shell as the agent. The smoke suite checks the view sheet, CPU geometry and real five-map bake, embedded VRM/GLB output, software WebGL frames, glTF validation, offline HTML and preservation of recorded CUDA findings. It does not certify a character.

## Character workflow

1. Follow the normal intake, eight-view generation, annotation and approval rules. Supply authorized artwork or use an image-capable agent. On POSIX do **not** include Windows-only `review_sheet.hpp`. Run `python -B tools/build_view_sheet.py` on the eight square PNGs. It keeps a common registration and draws guide lines from the front reference. Rerun after tagging the eyes and chin. It is a review plate, not a measurement pass.
2. Write stage-specific C++17 character drivers. Keep the Stage 3A bare-face check and approval before hair. Use `writeGLB` for the clay and bare-face outputs. Build the driver with `python -B tools/run_cpu.py --stage 3`. Pass any driver arguments after `--`. The runner defines `AVATAR_CPU_ONLY`, never defines the CUDA acceleration macros, and uses the existing CPU hair and weight-transfer implementations. In a shared driver, guard **only** calls to `avatar::inspect` and CUDA-only headers with `#ifndef AVATAR_CPU_ONLY`. Keep the nonzero-result failure check inside the CUDA branch. Never implement a dummy inspector returning zero.
3. For Stage 4, author `src/bake.cpp` instead of `src/bake.cu`. Use ordinary C++17 functions called by `main.cpp`, no CUDA kernels, no second main. See [the working CPU bake fixture](../tests/cpu_bake.cpp) and [the production atlas rules](quad-cage-topology.md). Use `OrthoProjectionRig`, check that all required views loaded, rasterize each UV mesh with `rasterizeMeshProjected`, add the character's detail stamps, dilate seams and export BaseColor, Shade, Normal, ORM and OutlineMask. Preserve de-lit materials and all normal texture gates. PNG I/O uses libpng on POSIX. Existing project-specific CUDA kernels must be ported, not just renamed.
4. Run `python -B tools/run_cpu.py --stage 4` then the standard verification suite. For Stages 5–8 pass the corresponding number. These builds include the VRM exporter and MikkTSpace; `bake.cpp` is required for Stage 4 and linked when present for later stages. Use the existing stage-specific output names. The runner builds and executes the character driver, not an entire avatar from an empty directory.
5. Keep all structural, facial, silhouette, appearance, texture, rigging, expression, motion and preservation gates. Use `--software --channel chromium` with `verify_avatar.mjs` for an explicit single run. With the environment variable set, existing verification commands use SwiftShader too. Check `verify_report.json` for `softwareRenderer`, nonblank pictures and the real validator result. A missing browser or WebGL failure is an error, not grounds for a skip.

## Clearance policy

The only exemption is CUDA static clearance (triangle intersections, buried penetrations and minimum layer spacing). Keep design spacing as a modeling target. After a successful CPU driver run for Stage 3, 4 or 8, `build/qa/stageN/clearance.json` records `SKIPPED` without invented counts or distances. The runner does not set an overall verdict or approve snapshots. Use separate CPU and GPU candidates; never reuse a skip to hide recorded failures or stale measurements.

In stage summaries and delivery notes disclose the unmeasured checks. Once all applicable gates pass and required human approvals are obtained, CPU production may continue through release. Report the profile and the skipped check separately; do not represent it as a fully CUDA-verified model. Failures from any remaining test still block progression. Dynamic eye/blink clearance, mesh quality, contact-sheet inspection and stress poses are **not** CUDA-only checks. For full static measurements, re-run the CUDA stage in a separate eligible workspace.

## Review from a server

On the server, with its existing Node.js 22+ runtime:

```sh
node --no-global-search-paths --no-addons "$SKILL/preview/preview_server.mjs" "$WORK" --port 14832
```

On the client, forward the actual printed port over SSH. For example, `ssh -N -L 14832:127.0.0.1:14832 user@server`, then open `http://127.0.0.1:14832/` locally. Keep the server bound to loopback. The interactive viewer uses the client's WebGL 2 browser, not a GPU on the server. Alternatively, build the standalone offline HTML with the normal production tool and view it locally. Both outputs can contain the character; share only with authorized reviewers.
