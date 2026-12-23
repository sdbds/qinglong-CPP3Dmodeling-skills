# 安装与环境

Linux 和 macOS 使用下方的 POSIX 命令。Windows 使用 PowerShell。制作工具、只读预览和预览器开发分别安装，查看已有项目不需要 CUDA。

## 快速安装 Skill

**只装 Skill 不需要 npx、Git 或 Python。** 可以把 [中文 README](../README.zh-CN.md) 开头的提示词交给编程助手，让它把解压后的完整 Skill 目录复制到当前客户端的用户级目录。手动复制请看第 3 节。遇到已有同名目录或联接请停止，不自动覆盖。

**可选的 npx 方式**：需要 Git、Codex 和带 npm / npx 的 Node.js 22.20.0 或更高版本。按 [Skills CLI](https://github.com/vercel-labs/skills#readme) 的命令格式，以下两个来源任选其一：

仓库发布后，可直接从 GitHub 安装：

```powershell
npx skills add sdbds/qinglong-CPP3Dmodeling-skills --skill qinglong-cpp3dmodeling-skills -a codex -g
```

本地已含完整 `skills/` 目录时，从仓库根目录安装当前版本：

```powershell
npx skills add . --skill qinglong-cpp3dmodeling-skills -a codex -g
```

使用 npx 时，可用 `npx skills ls -g -a codex` 确认名称。重新打开 Codex 会话。只看绿色包可直接跳到第 2 节。

## 环境速查

| 用途 | 需要的环境 |
| --- | --- |
| 绿色包看模型 | Windows x64，支持 WebGL 2 的浏览器。使用包内 Node，不安装 npm 依赖 |
| 直接运行仓库内预览器 | Linux、macOS 或 Windows，Node.js 22+，支持 WebGL 2 的浏览器 |
| CPU 制作 | Linux / macOS：C++17、libpng 1.6、pkg-config、Node.js 22+ 与 npm、Chromium；Windows：MSVC 和 Windows SDK，保留 WIC |
| Windows CUDA 制作 | Codex、Visual Studio 2022 C++ 工具链、Windows SDK、CUDA Toolkit 12/13、NVIDIA 驱动和 GPU、Node.js 22+ 与 npm、Edge 或 Chrome；uv 及 QA 环境由脚本准备 |
| 修改预览器源码 | Node.js 22+、npm。打包使用 PowerShell 7、签名的 Windows x64 Node.js 26.15.1 |

## Linux 无 GPU 服务器与 macOS

使用普通用户。Ubuntu 22.04 已在 WSL 下验证。macOS 提供同一套 C++17 路径，未做实机验收。制作端需要 Node.js 22+ 和 npm，复制 Skill 和只准备 uv 环境不需要 npm。

### 1. 工具链

- Debian / Ubuntu：请管理员安装 `build-essential pkg-config libpng-dev ca-certificates curl tar gzip`。Node.js 请单独检查版本，系统仓库的默认版本可能过低。
- macOS：安装 Xcode Command Line Tools、`libpng` 与 `pkgconf`。支持 Intel 和 Apple Silicon 的 uv 引导。
- 在服务器上确保 `HOME`、临时目录和浏览器缓存可写。无需显卡驱动、CUDA、X11 或 Xvfb。

### 2. 安装及自检

按 README 复制整个 Skill；或将 `SKILL` 指向已解压仓库里的 Skill 绝对路径。请用尚不存在的目录。精简的 Linux 服务器需要安装 Chromium 系统库时，将下方脚本调用改为 `sh "$SKILL/setup-cpu.sh" --with-deps "$WORK"`，此选项会运行 Playwright 的 `install-deps chromium`，可能需要 sudo；默认不提升权限。

```sh
SKILL="$HOME/.agents/skills/qinglong-cpp3dmodeling-skills"
WORK="$HOME/avatar-cpu"
sh "$SKILL/setup-cpu.sh" "$WORK"
cd "$WORK"
. .venv/bin/activate
export AVATAR_SOFTWARE_RENDERING=1
```

[setup-cpu.sh](../skills/qinglong-cpp3dmodeling-skills/setup-cpu.sh) 只用于显式创建新项目，拒绝覆盖已有目录。它复制引擎和工具，运行 [setup-uv.sh](../skills/qinglong-cpp3dmodeling-skills/setup-uv.sh)，准备项目中的 Node 依赖和无头 Chromium，并用临时合成角色自检白模、五张贴图、VRM/GLB、SwiftShader 渲染和离线 HTML。真实角色目录中不会生成样例或预先通过 QA。首次安装需要访问 GitHub、Python 软件源、npm 和 Playwright 下载站。

已有项目只初始化 uv：`sh "$SKILL/setup-uv.sh" "$WORK"`。脚本优先复用已有 uv，否则校验固定版本压缩包并安装到用户数据目录，不改 shell 配置。重新连接服务器时，在项目目录激活环境并重新导出 `AVATAR_SOFTWARE_RENDERING=1`。不使用 GPU 的浏览器测试仍然需要 Chromium 的系统库。

若自检因系统库缺失中断，在已创建的工作区补齐依赖后重试：

```sh
cd "$WORK"
tools/node_modules/.bin/playwright-core install-deps chromium
tools/node_modules/.bin/playwright-core install chromium --only-shell
AVATAR_HEADLESS_TOOLS="$PWD/tools" .venv/bin/python -B -m unittest discover -s "$SKILL/tests" -p test_cpu.py -v
```

### 3. 制作和远程审阅

将可使用的原画放到 `input/`，在工作区让助手按 [CPU 制作规范](../skills/qinglong-cpp3dmodeling-skills/references/cpu.md) 编写角色驱动。CPU 模式以 `src/bake.cpp` 和现有 C++ 光栅化器代替角色专用 CUDA 烘焙；软件渲染使用 Chromium 的 SwiftShader。检测报告中的 `softwareRenderer` 用于确认实际渲染设备。非 CUDA 检测失败一律不得改成跳过。

在服务器启动只读预览：

```sh
node --no-global-search-paths --no-addons "$SKILL/preview/preview_server.mjs" "$WORK" --port 14832
```

在客户端执行 `ssh -N -L 14832:127.0.0.1:14832 user@server`，然后用本地浏览器访问 `http://127.0.0.1:14832/`。若端口冲突，以服务实际打印的端口为准，替换转发目标端口。无需向公网开放预览端口。客户端使用自己的 WebGL 2，服务器无需显示器。只读预览不运行安装或建模脚本。

## Windows 安装流程

以下命令从仓库根目录执行，使用 x64 PowerShell。

## 1. 获取项目

可以解压仓库的源码 ZIP，进入仓库根目录，执行下面的最后一行。使用 Git 时执行全部三行：

```powershell
git clone https://github.com/sdbds/qinglong-CPP3Dmodeling-skills.git
Set-Location qinglong-CPP3Dmodeling-skills
$skill = (Resolve-Path .\skills\qinglong-cpp3dmodeling-skills).Path
```

预览器读取的是**角色工作目录**，而不是本仓库。正常项目包含 `build/stage3_face.glb` 或其他阶段模型、`build/qa/stageN/`、`state/pipeline_state.json` 和可选快照。仓库不附带角色项目。

## 2. 只读预览

- **绿色包**：将整个 `qinglong-CPP3Dmodeling-skills-Preview-win-x64.zip` 解压到可读取的位置，双击 `Start.cmd`，选择角色项目。也可将目录拖到启动器。不要单独打开模板 `preview.html`。
- **源码版**：安装 [Node.js](https://nodejs.org/) 后运行以下命令。请将示例路径改为已有的角色目录：

```powershell
$avatar = '..\Avatars\MyCharacter'
node --no-global-search-paths --no-addons "$skill\preview\preview_server.mjs" "$avatar" --port 0 --open
```

浏览器连接服务端打印的 `http://127.0.0.1:<端口>/`。按 Ctrl+C 停止。自动语言选择按浏览器偏好匹配中文、日语、英语、韩语；无匹配时默认英语。右上角可切换，手动选择保存在该浏览器当前站点。报告原文、项目路径、嵌在图片中的文字不改写。仅修改 C++ 源码不会刷新模型，需先重新导出。

**分享报告前**：请从角色工作目录运行检查。新报告中的本地文件字段相对此目录保存，目录外的文件只保留文件名。历史报告、原始素材里的文字和自定义元数据不自动改写，请另行核对。

没有 QA 文件时，预览器不会主动运行检测。请在对应制作阶段生成报告、差异图或动作分帧。动画演示与实际报告是两类证据。原有 `tools/build_preview.mjs` 输出的单文件 HTML 仍可离线双击，不具备实时更新功能。

## 3. 手动安装 Skill（仅在不使用 npx 时）

复制的是包含 `SKILL.md` 的**整个目录**，不要把仓库根目录或嵌套的 `skills/` 当成一个 Skill。以下示例遇到同名安装时会停止，避免覆盖已有版本、目录联接或个人修改：

```powershell
$skill = (Resolve-Path .\skills\qinglong-cpp3dmodeling-skills).Path
$skills = Join-Path $HOME '.agents\skills'
$destination = Join-Path $skills 'qinglong-cpp3dmodeling-skills'
if (Test-Path -LiteralPath $destination) { throw 'Existing skill: inspect and back up before upgrading.' }
New-Item -ItemType Directory -Path $skills -Force | Out-Null
Copy-Item -LiteralPath $skill -Destination $destination -Recurse
```

重新打开 Codex 会话，选中独立角色工作区并指定 `$qinglong-cpp3dmodeling-skills`。例如：“请从 input 里的设定图开始，整理角色特征，等我确认后再继续。” 旧项目不要自动覆盖 `src/` 或 `tools/`，先对照原始版本和自定义修改。

## 4. 完整建模环境

1. 安装 Visual Studio 2022 或 Build Tools 的“使用 C++ 的桌面开发”、MSVC x64 和 Windows SDK。使用 **Developer PowerShell for VS 2022 (x64)**。
2. 仅在 Windows CUDA 模式安装 [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)，检查 `CUDA_PATH`、`nvcc`、驱动和 GPU。Windows CPU 模式不需要这些组件。
3. 安装 Node.js 22+（含 npm）。uv 和 Python 不需要预装。
4. 准备 Edge 或 Chrome，供 `verify_avatar.mjs` 的无头浏览器检查使用。制作端依赖与绿色包隔离。

```powershell
Get-Command cl, node, npm.cmd
# 以下两行仅用于 CUDA 模式
nvcc --version
nvidia-smi
node --version
```

### CUDA 和 CPU 的边界

| 功能 | 没有 CUDA 时 |
| --- | --- |
| 已有模型的实时预览、QA 回放、离线 HTML | 使用浏览器的 WebGL 2，不要求 NVIDIA GPU |
| 白模和组装导出 | `tools/run_cpu.py` 显式使用 CPU 方案，无需链接 CUDA |
| `hair_field.cu` 毛发场计算 | [hair_template.hpp](../skills/qinglong-cpp3dmodeling-skills/assets/engine/hair_template.hpp) 含 CPU 求解路径 |
| `skinning.cu` 蒙皮权重转移 | [skinning.hpp](../skills/qinglong-cpp3dmodeling-skills/assets/engine/skinning.hpp) 含多线程 CPU 路径 |
| `clearance.cu` 穿模与间距 | [当前实现](../skills/qinglong-cpp3dmodeling-skills/assets/engine/clearance.cu) 需要 CUDA 设备，没有 CPU 等价门禁 |
| Stage 4 烘焙 | 使用 `src/bake.cpp` 调用现有 `texture_bake.hpp` 的多线程 CPU 投射和五图导出 |

仅将静态相交、内部穿透和层间距记录为 `SKIPPED`，不伪造零交叉结果。仍按原阈值设计服装和发层，保留眼部动态间距、拓扑、贴图、表情和动作等其他检查。若需要补测静态门禁，请在独立的 CUDA 候选版本中进行。

### 用 uv 准备 QA 环境

[setup-uv.ps1](../skills/qinglong-cpp3dmodeling-skills/setup-uv.ps1) 优先使用 PATH 上的 uv；缺少时从 [Astral 官方发布页](https://github.com/astral-sh/uv/releases/tag/0.10.10) 获取 Windows x64 版，校验固定 SHA-256，只将 `uv.exe` 安装到当前用户的 `%LOCALAPPDATA%\qinglong-cpp3dmodeling-skills\uv\0.10.10`，不改永久 PATH。首次运行需要网络。uv 按需获取 Python 3.11，并在角色工作区的 `.venv` 内安装 NumPy、Pillow 13.0.0 和 SciPy。已有非本脚本创建的环境只检查，不改包。检查失败时请选用干净工作区，不要删除旧环境。

脚本只在明确运行时安装。预览器不会触发安装，也不会写入角色目录。以后在角色目录中执行 `.\.venv\Scripts\Activate.ps1` 即可。若不便激活，可在运行检查时指定 `.\.venv\Scripts\python.exe`。

**仅对新工作区**，从仓库根目录初始化环境、模板、工具和制作端的 Node 依赖。已安装 Skill 时，也可以把 `$skill` 设为安装目录：

```powershell
$skill = (Resolve-Path .\skills\qinglong-cpp3dmodeling-skills).Path
$avatar = '..\Avatars\NewCharacter'
if (Test-Path -LiteralPath $avatar) { throw 'Use a new workspace' }
New-Item -ItemType Directory -Path $avatar | Out-Null
& "$skill\setup-uv.ps1" -Workspace $avatar
& "$avatar\.venv\Scripts\Activate.ps1"
foreach ($dir in 'input','views','config','build','state','output') {
    New-Item -ItemType Directory -Path (Join-Path $avatar $dir) | Out-Null
}
Copy-Item -LiteralPath "$skill\assets\engine" -Destination "$avatar\src" -Recurse
Copy-Item -LiteralPath "$skill\scripts" -Destination "$avatar\tools" -Recurse
npm.cmd install --prefix "$avatar\tools" --ignore-scripts
```

把已获授权的设定图放到 `input/`。让 Codex 按 [SKILL.md](../skills/qinglong-cpp3dmodeling-skills/SKILL.md) 完成参考视图、配置和角色专用的 `src/main.cpp`、`src/bake.cpp`（CUDA 模式为 `src/bake.cu`）。这两个入口不是通用模板，缺少时不要直接编译。参考视图确认后，由 Skill 在制作头发前自动执行轮廓准备与裸脸检查。预览端不需要同步到角色目录。

## Stage 2.5：建模前提取头部参考法线（可选，默认关闭，仅头部）

因本地法线推理需额外下载约 428 MiB 的权重，**该步骤默认关闭**（常规流程在八视图验收后直接进入 Stage 3A 裸脸轮廓准备与检查）。仅当用户显式要求开启法线辅助时，在八视图验收后、Stage 3A 开始前，仅用原画和**四张无标注头部单图** `views/head_{front,left,right,back}.png`（共 5 张图，不对全身 `body_*` 视图做推理）准备相机空间法线：可使用微软 DAViD Base 本地 CPU 推理（需准备 ONNX Runtime 和约 428 MiB 权重），也可通过 `--normals-dir` 导入已配准的 5 张法线图（无需安装推理依赖）。基础安装和预览器不自动下载模型。详见[准备命令与输入要求](../skills/qinglong-cpp3dmodeling-skills/references/reference-normals.md)。

## 构建与测试

普通用户无需重新打包。预览器开发者可从仓库根目录执行：

```powershell
npm.cmd ci --prefix preview-src --ignore-scripts
npm.cmd --prefix preview-src test
npm.cmd --prefix preview-src run build
node tools/skill-inventory.mjs --update
node tools/skill-inventory.mjs
```

`--update` 仅在有意修改并审核了 Skill 或前端产物后使用。普通完整性检查只用最后一行。清单不包含自身和本机 Node 运行时。库中的 `dist/app.js` 是已编译的交付物，源文件在 `preview-src/`。

```powershell
$avatar = (Resolve-Path -LiteralPath $avatar).Path
Push-Location $skill
& "$avatar\.venv\Scripts\python.exe" -B -m unittest discover -s tests -v
Pop-Location
# 已有包含 Stage 4 产物的角色工作区时，可做桌面/移动端语言回归
node preview-src/tests/localization.mjs "$avatar" preview-src/checks
# 可选：使用通过签名及固定哈希检查的 Windows x64 Node 26.15.1
.\preview-src\pack.ps1 -NodeExe (Get-Command node.exe).Source
```

原生回归在临时目录编译，跳过 MSVC/CUDA 测试不等于编译验证通过。打包产物和校验文件输出在 `release/`，不提交 Git。切换打包运行时版本须同时更新签名与哈希检查、许可文件，再独立解压验证。
