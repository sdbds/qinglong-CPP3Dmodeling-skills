# 用仓库八视图验证法线建模

本实验只用了 [02-views.png](workflow/02-views.png) 中的八张图来拟合几何。[01-design.png](workflow/01-design.png) 的原画用于 Stage 2.5 的身份对照，不当作第九个正交相机。没有读取旧白模，也没有拿候选模型的渲染图生成参考法线。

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
python -B tools/build_normal_draft.py --source ../../docs/workflow/01-design.png --crop 1012 179 1612 779 --head-res 148 --body-res 336
python -B ../../tools/refine-normal-demo.py .
```

按[白模导出说明](../skills/qinglong-cpp3dmodeling-skills/references/normal-draft.md)编译 C++ 工具，运行一次普通导出，再运行一次 `--refined`。对 `seed`、`sculpt`、`refined` 分别运行 `verify_avatar.mjs` 和 `check_normals.py`。注意沿用上面的 `--source`、`--crop`，头高为 `--head-height-m 0.2567`。复核轮廓时对相应目录运行 `check_silhouette.py`，站高为 `--height-m 1.68`。重新生成会替换实验产物，应将自行修改的网格另存到独立文件。
