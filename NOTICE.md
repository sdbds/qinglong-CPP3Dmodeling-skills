# 项目与第三方声明

[**qinglong-CPP3Dmodeling-skills**](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills) · Qing Long (@sdbds)

仓库许可证见 [LICENSE](LICENSE)。以下第三方组件保留各自的版权和许可文本：

| 组件 | 来源及随附文件 |
| --- | --- |
| JSON for Modern C++ 3.12.0 | [nlohmann/json](https://github.com/nlohmann/json)，[json.hpp](skills/qinglong-cpp3dmodeling-skills/assets/engine/third_party/json.hpp)，MIT 声明如下 |
| MikkTSpace | [mmikk/MikkTSpace](https://github.com/mmikk/MikkTSpace)，原声明保留在 [mikktspace.h](skills/qinglong-cpp3dmodeling-skills/assets/engine/third_party/mikktspace.h) 和 [mikktspace.c](skills/qinglong-cpp3dmodeling-skills/assets/engine/third_party/mikktspace.c) |
| Three.js、@pixiv/three-vrm、@pixiv/three-vrm-animation、Lucide | [前端构建清单](preview-src/package.json)，许可文本保留在 [预编译入口](skills/qinglong-cpp3dmodeling-skills/preview/dist/app.js) 文件开头 |
| Node.js | 仅 Windows 绿色包包含运行时，随附 [Node.js 及内含组件许可](skills/qinglong-cpp3dmodeling-skills/preview/runtime/LICENSE.txt) |

开发和测试依赖见 [锁定清单](preview-src/package-lock.json)，角色制作端的 Node 依赖见 [scripts/package.json](skills/qinglong-cpp3dmodeling-skills/scripts/package.json)。本仓库不分发 CUDA Toolkit、Visual Studio、浏览器或角色项目素材。

## JSON for Modern C++: MIT License

Copyright (c) 2013–2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
