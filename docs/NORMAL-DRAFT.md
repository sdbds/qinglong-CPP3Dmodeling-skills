# 用仓库参考视图验证法线建模（现行 Stage 2.5 为仅头部模式）

> **现行规范说明（Head-Only Stage 2.5）：** 现行可选 Stage 2.5（默认关闭）已收敛为**仅头部（Head-Only）**范围：`prepare_reference_normals.py` 仅处理原画 `source` 与四张头部单图 `views/head_{front,left,right,back}.png`（共 5 张法线图，不对 `body_*` 做推理），`build_normal_draft.py`、`fit_normal_cage.py` 与 `check_normals.py` 也均仅针对头部四视图运行。下文前两节保留早期八视图全身对照实验的原始测量记录，用于解释为何全身不采用法线自动建壳/回写，而收敛为仅头部可选辅助。

早期全量实验曾使用 [02-views.png](workflow/02-views.png) 中的八张图来拟合几何。[01-design.png](workflow/01-design.png) 的原画用于 Stage 2.5 的身份对照，不当作正交相机。没有读取旧白模，也没有拿候选模型的渲染图生成参考法线。

![原图、轮廓分区、法线拟合与后续修形](workflow/normal-draft-experiment.png)

| 版本 | 输入和实际操作 | 八个方向平均夹角 | 平均有效覆盖 |
| --- | --- | ---: | ---: |
| seed | 按正面和左侧面人工描出分层轮廓，再形成初始四边形网格 | 28.37° | 83.4% |
| sculpt | 同一网格，使用八视图的法线移动顶点 | 24.72° | 83.2% |
| refined | 在拟合面上另行处理眼睑、鼻唇、手指、服饰和侧面轮廓 | 25.44° | 85.6% |

这里的平均值是八个视角各自均值的算术平均。只有前两行能隔离法线拟合的贡献。法线拟合后，头部顶点的均方根位移约 1.52 mm，全身部分约 6.20 mm。八个方向的平均角误差都下降了，但这是**拟合输入的误差，不是独立的相似度评分**。修形后部分视觉细节更清楚，法线误差却略有上升。

修形版全身正、左、右、背轮廓 IoU 为 0.912、0.891、0.894、0.913，**没有通过现有 Stage 3 轮廓门禁**。下颌、发梢和服装边缘仍有偏差。约 82.7 万三角面的分件白模用于继续雕刻，不是满足实时预算、拓扑、穿模或绑定要求的生产模型。

## 复现

从仓库根目录准备一个全新的实验目录：

```sh
python -B tools/prepare-normal-demo.py build/normal-fit
```

这个脚本只认识当前展示板的版式。它提取各单图、插值处理校准线所在的行，并把[手工描出的分区](../tools/normal-demo-layers.json)转换到各视图坐标。不可把示例分区套给别的角色。

在实验目录中按 [安装说明](INSTALL.md) 准备 QA 环境和制作端 `tools/`、`src/`，不覆盖 `config/` 或 `views/`。准备 [DAViD 法线权重](../skills/qinglong-cpp3dmodeling-skills/references/reference-normals.md)，再运行：

```sh
python -B tools/prepare_reference_normals.py --source ../../docs/workflow/01-design.png --crop 1012 179 1612 779
python -B tools/build_normal_draft.py --source ../../docs/workflow/01-design.png --crop 1012 179 1612 779 --head-res 148
```

> 注：现行 `prepare_reference_normals.py` 与 `build_normal_draft.py` 仅生成和拟合头部四视图（无 `--body-res` 参数）；`tools/refine-normal-demo.py` 也已同步为可选的仅头部人工修形示例脚本（可在 `sculpt.obj` 基础上运行 `python -B tools/refine-normal-demo.py build/normal-fit` 生成头部 `refined.obj`）。

按[头部白模导出说明](../skills/qinglong-cpp3dmodeling-skills/references/normal-draft.md)编译 C++ 工具并导出头部草稿 GLB。对 `seed`、`sculpt` 分别运行 `verify_avatar.mjs --mode clay,ortho --head-only-portrait` 和 `check_normals.py`（四张头部视图对比）。注意沿用上面的 `--source`、`--crop`，头高为 `--head-height-m 0.2567`。复核轮廓时对相应目录运行 `check_silhouette.py`，站高为 `--height-m 1.68`。重新生成会替换实验产物，应将自行修改的网格另存到独立文件。

## 对照实验：直接调整原有四边形网格

已有中性网格时，不必再描 30 组轮廓或转接高密度白模。这个实验用同一张展示板、[可见五官锚点](../tools/normal-demo-anchors.json)和[仓库头部模板](../tools/normal-cage-demo.cpp)。按颜色、裸露皮肤和真实遮挡筛选像素，右侧不参加法线求解。保留相同的网格和相同的可见像素比较，不能与上面的整幅图均值直接横比。

| 相机 | 共同皮肤像素 | 基础网格 | 仅调法线 |
| --- | ---: | ---: | ---: |
| 正面 | 12,585 | 24.09° | 23.72° |
| 左侧 | 11,170 | 20.11° | 19.78° |
| 右侧（留出） | 5,476 | 15.14° | 14.97° |

后脑被头发挡住，无有效皮肤样本，不计为零误差。6,565 个 Face 顶点中 258 个移动，最多 0.8 mm，四方向的固定三角划分轮廓变化均为 0 像素。眼球、眉睫不动。以上是 `fit_report.json` 的投影诊断，不是实渲相似度。留出只针对法线求解，不是独立角色测试集。

用真实 GLB 跑裸脸检查，画面右眼的下巴锁定 IoU 在 `base`、`fit` 中均为 0.595。另用 `adjusted` 单独修改眼位、眼裂和睫毛等模板参数后为 0.821，中心误差从 10.92 降到 1.12 像素。**这部分改善不来自法线**。画面左眼被刘海遮挡，标为 `OCCLUDED`，不以露出的一截估算完整眼宽；三次检查均为 `REVIEW`，不是通过。不将此样例用于生产放行。

![原画、高密度雕刻稿与分件四边形实验稿对照](workflow/normal-cage-experiment.png)

图中第三列是另做的分件实验，不是下面的裸脸复现命令自动生成的全身。发束和衣物仍依赖角色专用曲线，只采用了脸部与头发底层的法线修形。帽子与外套虽在拟合视角改善，留出侧的共同区域误差却分别从 33.64° 升至 34.59°、49.09° 升至 49.40°，因此保留原网格。

分件稿 98,796 个三角面，不是旧稿直接减面。两版均仅按剪影配准复测时，分件稿的八视图整图平均夹角为 27.96°，没有超过旧稿的 25.44°。全身正、左、右、背轮廓 IoU 为 0.947、0.894、0.865、0.935，整体轮廓检查仍为 `FAIL`。这支持按部件试用法线微调，不支持自动全量回写。

### 复现裸脸对照

1. 在仓库根目录运行 `python -B tools/prepare-normal-demo.py build/cage-study --cage`。进入新目录，按上节准备制作端 `tools/`、`src/` 和 Stage 2.5 法线，沿用同一原画、裁剪与权重。此模式不读取旧的多边形分区。
2. 编译示例。Windows 开发者终端使用下方命令；其他平台可用 `c++ -std=c++17 -O2 -Isrc ../../tools/normal-cage-demo.cpp src/export_glb.cpp -o build/normal-cage-demo`，调用时去掉 `.exe`。

```sh
python -B tools/check_face_priors.py --prepare
cl /nologo /utf-8 /std:c++17 /EHsc /O2 /Isrc ../../tools/normal-cage-demo.cpp src/export_glb.cpp /Fe:build/normal-cage-demo.exe
build/normal-cage-demo.exe base
python -B tools/fit_normal_cage.py --part head --source ../../docs/workflow/01-design.png --crop 1012 179 1612 779
python -B tools/fit_normal_cage.py --part head --source ../../docs/workflow/01-design.png --crop 1012 179 1612 779 --check
```

3. 检查 `build/normal_fit/head/review.png` 与报告，再运行 `build/normal-cage-demo.exe fit` 和 `build/normal-cage-demo.exe adjusted`。后者重新构造网格，不叠加旧补丁。将下列命令中的 `NAME` 依次换成 `base`、`fit`、`adjusted`，各自保留证据。第二条会因遮挡返回 1；不要把它解释成通过。

```sh
python -B tools/check_face_priors.py --prepare --out-dir build/qa/NAME
python -B tools/check_face_priors.py --model build/cage_NAME.glb --out-dir build/qa/NAME
```

实际项目按[头部网格直接修形说明](../skills/qinglong-cpp3dmodeling-skills/references/normal-fit.md)逐件复核，并对最终组装 GLB 单独运行原有的四张头部视图法线诊断（`check_normals.py`）与全部硬性门禁检查。
