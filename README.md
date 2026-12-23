# qinglong-CPP3Dmodeling-skills

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

## Install

**Linux · macOS · Windows x64 · Codex.** Recommended for modeling: **GPT 6.3 Astra exhigh** or higher. You don't need an LLM to review an existing model.

### Ask your coding agent to install it

```text
Install qinglong-cpp3dmodeling-skills for my coding agent.
Prefer a local copy of https://github.com/sdbds/qinglong-CPP3Dmodeling-skills
or download its source ZIP. Locate the agent's user skills folder
(for Codex: $HOME/.agents/skills). Stop if the skill is already installed.
Copy the complete skills/qinglong-cpp3dmodeling-skills directory there.
No npx required. Verify SKILL.md and the hashes in engine_manifest.json,
then report the install path and missing tools. Ask before setting up a new workspace:
setup-cpu.sh on Linux/macOS or setup-uv.ps1 on Windows. Do not edit existing projects.
```

**Manual install:** copy `skills/qinglong-cpp3dmodeling-skills/` to `$HOME/.agents/skills/qinglong-cpp3dmodeling-skills/` and open a new Codex session. The copy method needs neither Git nor Node.js. Do not overwrite a previous install.

### Optional: install with npx

With Git and [Node.js](https://nodejs.org/) 22.20+ (npm/npx), use the [Skills CLI](https://github.com/vercel-labs/skills#readme) once the repository is published:

```powershell
npx skills add sdbds/qinglong-CPP3Dmodeling-skills --skill qinglong-cpp3dmodeling-skills -a codex -g
```

From a local checkout, run `npx skills add . --skill qinglong-cpp3dmodeling-skills -a codex -g` instead. Reopen Codex after installation.

### Dot prompt

```text
use subagent as GPT-6.3 Astra | persistent to complete 3D modeling with qinglong-CPP3Dmodeling-skills.
Save the generated deliverables to my cloud drive.
```

### Set up the environment

**Just reviewing a model?** Extract the entire Windows x64 portable ZIP, run `Start.cmd`, and choose the **avatar workspace**, not this repository. The ZIP includes Node.js 26.15.1 LTS. From a checkout, run [preview/Start.cmd](skills/qinglong-cpp3dmodeling-skills/preview/Start.cmd) with Node.js 22+. Both need a WebGL 2 browser. Neither needs CUDA, npm packages in the project, a CDN, or an LLM at runtime.

#### Linux servers and macOS · CPU

**No GPU or display required.** Use Node.js 22+ with npm. On Ubuntu, install `build-essential pkg-config libpng-dev curl ca-certificates`. On macOS, install Xcode Command Line Tools, `libpng` and `pkgconf`. Use a new workspace path. The Linux path has been tested on Ubuntu 22.04 under WSL; macOS has not been hardware-tested.

```sh
SKILL="$HOME/.agents/skills/qinglong-cpp3dmodeling-skills"
WORK="$HOME/avatar-cpu"
sh "$SKILL/setup-cpu.sh" "$WORK"
cd "$WORK"
. .venv/bin/activate
export AVATAR_SOFTWARE_RENDERING=1
```

[setup-cpu.sh](skills/qinglong-cpp3dmodeling-skills/setup-cpu.sh) installs the production tools and headless Chromium, then tests a generated model, five texture maps, dual export and software rendering. On a minimal Linux server, add `--with-deps` before `"$WORK"` to request Chromium system libraries (may require sudo). For Python QA only, run `sh "$SKILL/setup-uv.sh" .` in an existing workspace. [CPU workflow and SSH preview](skills/qinglong-cpp3dmodeling-skills/references/cpu.md).

**What gets skipped?** Only CUDA static intersections, buried penetrations and layer spacing are marked `SKIPPED`, never `PASS`. C++17 bakes the textures in `src/bake.cpp`; SwiftShader renders QA images. Keep all other checks, including eye clearance, texture, rig, expression and motion tests.

#### Windows x64

**For the Windows CUDA profile**, use Visual Studio 2022 or Build Tools with Desktop development with C++, MSVC x64 and Windows SDK, an NVIDIA GPU with a compatible driver and [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12 or 13, Node.js 22+ with npm, and Edge or Chrome.

In **Developer PowerShell for VS 2022 (x64)**, open a new avatar workspace. Run [setup-uv.ps1](skills/qinglong-cpp3dmodeling-skills/setup-uv.ps1) there. It finds or installs [uv](https://docs.astral.sh/uv/getting-started/installation/), provisions Python 3.11 as needed and prepares NumPy, Pillow 13.0.0 and SciPy in `.venv`. No separate Python or pip setup is needed.

```powershell
$skill = Join-Path $HOME '.agents\skills\qinglong-cpp3dmodeling-skills'
& "$skill\setup-uv.ps1"
.\.venv\Scripts\Activate.ps1
```

The first setup needs network access. On subsequent visits, activate the environment with the last line. If your agent uses another skill directory, adjust `$skill`.

#### Start modeling

Put artwork you have permission to use in `input/`. Start Codex in this environment and ask: **“Use `$qinglong-cpp3dmodeling-skills` to inspect the reference, draft the proportions and wait for my approval.”** The agent sets up the project tools and their Node dependencies during production. Supply missing views or use an agent with image generation.

[Detailed Windows setup and viewer build instructions (Chinese)](docs/INSTALL.md) · [Agent workflow](skills/qinglong-cpp3dmodeling-skills/SKILL.md)

## Why model in C++?

- **Skip Blender.** C++17 constructs the mesh, rig and expressions directly. Bake textures on the CPU or use CUDA for acceleration and static clearance checks. Parameters and source changes can be reviewed as diffs.
- **Spend fewer tokens on repeated work.** The agent reuses the engine, exporters, checks and precompiled viewer instead of writing them for each character. It can inspect a failed measurement and its image rather than reload an entire project.
- **Catch the expensive mistakes early.** A misplaced eyelid is easier to fix before the bangs, textures and expressions exist. Separate measurements for eye position, tilt, overlap and jaw width point to the parameter that needs attention.
- **Keep approved work intact.** Stage snapshots and preservation checks make unintended changes visible during revisions.

Token use and iteration counts depend on the artwork, agent and requested changes. This is a guided workflow, not one-click character generation.

## Production workflow

Actual project images, through Stage 4. The material pass is in progress. Later stages below describe the workflow, not results for this character.

| 01 · Character sheet | 02 · Eight reference views |
| :---: | :---: |
| ![01 · Character sheet](docs/workflow/01-design.png) | ![02 · Eight reference views](docs/workflow/02-views.png) |

| 03A · Before hair | 03B · Clay and hair | 04 · Materials |
| :---: | :---: | :---: |
| ![03A · Before hair](docs/workflow/03a-face.png) | ![03B · Clay and hair](docs/workflow/03b-clay.png) | ![04 · Materials](docs/workflow/04-materials.png) |

![04 · Orthographic turnaround](docs/workflow/04-turnaround.png)

[All eight stages (English diagram)](docs/workflow.svg)

| Stage | What happens |
| --- | --- |
| 1 · Brief | Identify defining features, asymmetry, colors and body proportions from the concept. |
| 2 · Views | Review four head and four full-body views. Approve their alignment before modeling. |
| 2.5 · Head normals (optional, off by default) | When explicitly enabled, estimate head-only [camera-space normals](skills/qinglong-cpp3dmodeling-skills/references/reference-normals.md) from the concept and four approved head views (5 maps total; ~428 MiB local ONNX or imported maps); skipped by default. |
| 3 · Head blockout (optional) | When Stage 2.5 is enabled, [fit a head reference draft](skills/qinglong-cpp3dmodeling-skills/references/normal-draft.md) or [adjust existing head quads](skills/qinglong-cpp3dmodeling-skills/references/normal-fit.md) with visible regions and a held-out head view. [Board experiments](docs/NORMAL-DRAFT.md) are not approvals. |
| 3A · Face first | The agent traces the reference, then tests the actual hairless head with the chin and centerline locked. It checks each eye, lid, lash tip, cheek and jaw. Only a current **PASS** unlocks hair. |
| 3B · Shape | Build layered hair, body and clothing. Inspect clay renders, wireframes, silhouettes and clearances. Per-pixel head normal differences are advisory, not a gate. |
| 4 · Materials | Assemble the model, check UVs and garment details, and produce MToon and PBR variants. |
| 5–6 · Rig and expressions | Test the humanoid rig, skinning and spring bones, then facial expressions and gaze. |
| 7 · Delivery | Validate motion and metadata. Release verified VRM 1.0, GLB and PNG textures. |
| 8 · Revisions | Change only the requested parts and compare protected data with the approved snapshot. |

### Review without rebuilding

The read-only viewer follows exported models and saved QA results. Compare versions or play through captured frames and explanatory animations. A verified version is not a passing score. The interface follows the browser's language and remembers a manual choice of English, Chinese, Japanese or Korean. Original reports are not translated. A standalone offline HTML export is also available.

The repository includes the [skill and engine](skills/qinglong-cpp3dmodeling-skills/), [viewer source and tests](preview-src/) and [integrity checker](tools/skill-inventory.mjs), not a character project. Please omit private artwork, model files, credentials and personal paths from issue reports.

[Qing Long (@sdbds)](https://github.com/sdbds) · [GitHub](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills) · [GNU AGPL v3](LICENSE) · [NOTICE](NOTICE.md)
