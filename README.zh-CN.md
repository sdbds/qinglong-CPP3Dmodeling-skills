# qinglong-CPP3Dmodeling-skills

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

## 安装

**Linux · macOS · Windows x64 · Codex。** 建模推荐使用 **GPT 6.3 Astra exhigh** 或更高配置。只看已有模型不需要 LLM。

### 让 LLM 直接安装

```text
请为我的编程助手安装 qinglong-cpp3dmodeling-skills。
优先使用 https://github.com/sdbds/qinglong-CPP3Dmodeling-skills 的本地副本，
没有就下载该仓库的源码 ZIP。找到当前助手的用户级 skills 目录，
Codex 默认使用 $HOME/.agents/skills。若已存在同名 Skill，请停止，不覆盖。
把仓库中的 skills/qinglong-cpp3dmodeling-skills 整个目录复制进去，不要求 npx。
确认 SKILL.md 存在，按 engine_manifest.json 校验文件哈希，报告安装路径和缺少的工具。
经我确认再准备新工作区：Linux/macOS 用 setup-cpu.sh，Windows 用 setup-uv.ps1。
不要修改已有角色或开始正式建模。
```

**手动安装**：将 `skills/qinglong-cpp3dmodeling-skills/` 整个目录复制到 `$HOME/.agents/skills/qinglong-cpp3dmodeling-skills/`，然后新开 Codex 会话。复制安装不需要 Git 或 Node.js。已有同名安装时请勿覆盖。

### 可选：用 npx 安装

若已安装 Git 和自带 npm / npx 的 [Node.js](https://nodejs.org/) 22.20+，仓库发布后也可以使用 [Skills CLI](https://github.com/vercel-labs/skills#readme)：

```powershell
npx skills add sdbds/qinglong-CPP3Dmodeling-skills --skill qinglong-cpp3dmodeling-skills -a codex -g
```

已有本地源码时，改在仓库根目录运行 `npx skills add . --skill qinglong-cpp3dmodeling-skills -a codex -g`。安装后新开 Codex 会话。

### Dot 使用提示词

```text
use subagent as GPT-6.3 Astra | persistent to complete 3D modeling with qinglong-CPP3Dmodeling-skills.
生产内容保存到网盘。
```

### 准备运行环境

**只看模型**：完整解压 Windows x64 绿色包，双击 `Start.cmd`，选择**角色项目根目录**，不要选择本仓库。绿色包自带 Node.js 26.15.1 LTS。也可以装好 Node.js 22+ 后从仓库运行 [preview/Start.cmd](skills/qinglong-cpp3dmodeling-skills/preview/Start.cmd)。两者都需要支持 WebGL 2 的浏览器。预览时不需要 CUDA、角色项目里的 npm 依赖、CDN 或 LLM。

#### Linux 无 GPU 服务器与 macOS

**不需要显卡或桌面环境。** 准备带 npm 的 Node.js 22+。Ubuntu 需安装 `build-essential pkg-config libpng-dev curl ca-certificates`；macOS 需安装 Xcode 命令行工具、`libpng` 和 `pkgconf`。请指定尚不存在的新工作目录。Linux 已在 WSL 的 Ubuntu 22.04 下验证，macOS 尚未实机验证。

```sh
SKILL="$HOME/.agents/skills/qinglong-cpp3dmodeling-skills"
WORK="$HOME/avatar-cpu"
sh "$SKILL/setup-cpu.sh" "$WORK"
cd "$WORK"
. .venv/bin/activate
export AVATAR_SOFTWARE_RENDERING=1
```

[setup-cpu.sh](skills/qinglong-cpp3dmodeling-skills/setup-cpu.sh) 会准备 uv、制作端依赖和无头 Chromium，并用合成模型自检五张贴图、双格式导出和软件渲染。精简 Linux 系统如需安装浏览器系统库，可在 `"$WORK"` 前加 `--with-deps`，可能需要 sudo。已有工作区只准备 Python 环境时，在其中运行 `sh "$SKILL/setup-uv.sh" .`。详见 [CPU 流程与 SSH 远程预览](skills/qinglong-cpp3dmodeling-skills/references/cpu.md)。

**只跳过 CUDA 静态检查。** 表面相交、内部穿透和层间距标为 `SKIPPED`，不计为通过。C++17 在 `src/bake.cpp` 中完成贴图烘焙，SwiftShader 负责 QA 渲染。眼部间距、轮廓、材质、绑定、表情和动作等其他门禁照常执行。

#### Windows x64

**Windows CUDA 模式**需要 Visual Studio 2022 或 Build Tools（使用 C++ 的桌面开发、MSVC x64、Windows SDK）、NVIDIA 显卡及兼容驱动、[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12 或 13、带 npm 的 Node.js 22+，以及 Edge 或 Chrome。

用 **Developer PowerShell for VS 2022 (x64)** 进入新角色工作目录，运行 [setup-uv.ps1](skills/qinglong-cpp3dmodeling-skills/setup-uv.ps1)。脚本会查找 [uv](https://docs.astral.sh/uv/getting-started/installation/)，缺少时自动安装，按需获取 Python 3.11，并在 `.venv` 中准备 NumPy、Pillow 13.0.0、SciPy。不需要单独安装 Python 或配置 pip。

```powershell
$skill = Join-Path $HOME '.agents\skills\qinglong-cpp3dmodeling-skills'
& "$skill\setup-uv.ps1"
.\.venv\Scripts\Activate.ps1
```

首次准备环境需要联网。以后重新进入工作目录时，只需执行最后一行激活环境。若安装位置不同，请把 `$skill` 改成实际目录。

#### 开始建模

把有权使用的设定图放入 `input/`，在此环境启动 Codex，告诉它：**“使用 `$qinglong-cpp3dmodeling-skills` 阅读设定图，先整理角色特征与比例，等我确认。”** 制作时由助手准备项目工具和相应的 Node 依赖。缺少的视图可以自行提供，或交给有图像生成能力的助手补齐。

[详细环境安装与预览器构建](docs/INSTALL.md) · [Skill 执行流程](skills/qinglong-cpp3dmodeling-skills/SKILL.md)

## 为什么直接用 C++ 建模？

- **跳过 Blender。** 用 C++17 直接构建网格、骨架和表情，CPU 可直接烘焙贴图；CUDA 可加速计算并执行静态间距检查。形状参数和代码改动都能逐项对比。
- **减少重复消耗的 Token。** 引擎、导出器、检查脚本和预编译预览器可以复用，不用每个角色都重写。某一项失败时，助手可以只读对应的测量值和证据图。
- **尽早发现偏差，减少返工轮数。** 例如眼睛看起来不像原画时，门禁会区分位置、倾角、轮廓重合度和下颌宽度。头发、贴图和表情还没制作，修正眼睑就不用连带重做这些内容。
- **保护已确认的成果。** 阶段快照和保留项检查可以发现局部修改是否意外影响其他部位。

实际 Token 消耗和迭代轮数取决于原画、助手和修改要求。一键安装只负责安装 Skill，不等于一键生成成品。

## 制作流程

以下是项目的真实阶段图。目前材质阶段仍在制作中，后续阶段只说明流程，不代表该角色已经验收。

| 01 · 角色设定 | 02 · 八视图 |
| :---: | :---: |
| ![01 · 角色设定](docs/workflow/01-design.png) | ![02 · 八视图](docs/workflow/02-views.png) |

| 03A · 先做脸 | 03B · 头发与白模 | 04 · 材质贴图 |
| :---: | :---: | :---: |
| ![03A · 先做脸](docs/workflow/03a-face.png) | ![03B · 头发与白模](docs/workflow/03b-clay.png) | ![04 · 材质贴图](docs/workflow/04-materials.png) |

![04 · 全身正交四视图](docs/workflow/04-turnaround.png)

[完整八阶段流程图（英文）](docs/workflow.svg)

| 阶段 | 工作内容 |
| --- | --- |
| 1 · 角色设定 | 从原画整理角色特征、不对称细节、配色与身体比例。 |
| 2 · 参考视图 | 核对头部和全身各四个方向的视图，确认对齐后再建模。 |
| 2.5 · 头部参考法线（可选，默认关闭） | 显式开启时，仅从原画和四张无标注头部单图[估计相机空间法线](skills/qinglong-cpp3dmodeling-skills/references/reference-normals.md)（共 5 张图；需约 428 MiB 本地 ONNX 模型或导入法线图）；默认跳过直达 3A。 |
| 3 · 头部白模起稿（可选） | 开启 Stage 2.5 时可先做头部起稿或[直接拟合现有头部四边形网格](skills/qinglong-cpp3dmodeling-skills/references/normal-fit.md)，留出一面复核，按部件选择是否采用。[展示板实测与复现](docs/NORMAL-DRAFT.md)，不计为验收。 |
| 3A · 先做脸 | 助手先提取原画轮廓，再锁定下巴和中线检查实际裸脸模型。逐眼核对眼裂、眼睑、睫尾，并检查脸颊和下颌宽度。只有当前模型 **PASS** 才能制作头发。 |
| 3B · 整体造型 | 分层制作头发，构建身体和服装，检查白模、线框、轮廓与间距。四张头部视图的白模法线夹角热图仅供诊断，不影响验收。 |
| 4 · 材质贴图 | 组装模型，检查 UV 和服装细节，制作 MToon 与 PBR 版本。 |
| 5–6 · 绑定和表情 | 验证人形骨架、蒙皮、弹簧骨，再测试面部表情与视线。 |
| 7 · 交付 | 验证动作和元数据，交付通过检查的 VRM 1.0、GLB 和 PNG 贴图。 |
| 8 · 局部修改 | 只改指定部位，对照已批准的快照检查其他受保护内容。 |

### 不用重新构建也能审阅

只读预览器跟踪已导出的模型和保存的 QA 结果，支持版本对比、实测分帧和原理演示。**版本已核验不等于 QA 通过。** 界面默认跟随浏览器语言，支持中、日、英、韩四语，并记住手动选择。报告原文不改写。也保留了可离线打开的单文件 HTML。

仓库包含 [Skill 和引擎](skills/qinglong-cpp3dmodeling-skills/)、[预览器源码与测试](preview-src/) 和 [完整性校验工具](tools/skill-inventory.mjs)，不含角色项目。反馈问题时请移除私人原画、模型文件、凭据和个人路径。

[Qing Long (@sdbds)](https://github.com/sdbds) · [GitHub](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills) · [GNU AGPL v3](LICENSE) · [NOTICE](NOTICE.md)
