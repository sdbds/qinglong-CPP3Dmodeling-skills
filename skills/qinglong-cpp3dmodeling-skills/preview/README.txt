qinglong-CPP3Dmodeling-skills  |  Qing Long
https://github.com/sdbds/qinglong-CPP3Dmodeling-skills

English: Open Start.cmd and select the avatar workspace (not the skill folder).
Choose English, 中文, 日本語 or 한국어 in the top bar. Only original reports give test results.
The portable Windows build includes Node.js 26.15.1 LTS. A source checkout needs Node.js 22+.

日本語：Start.cmd を開き、アバターのプロジェクトを選択します。
右上で言語を切り替えられます。デモは検査結果そのものではありません。
Windows 配布版には Node.js 26.15.1 LTS が同梱されています。ソース版には Node.js 22 以降が必要です。

한국어: Start.cmd를 실행하고 캐릭터 프로젝트 폴더를 선택하세요.
기본 언어는 브라우저 설정을 따르며 오른쪽 위에서 변경할 수 있습니다.
시연은 검사 결과가 아닙니다. 실제 결과는 원본 보고서를 확인하세요.
Windows 배포판에는 Node.js 26.15.1 LTS가 포함되어 있습니다. 소스 버전에는 Node.js 22 이상이 필요합니다.

预览页面跟随浏览器语言，也可在右上角选择中文、日语、英语或韩语。

1. 解压整个文件夹。双击 Start.cmd 选择包含 build、state 或 output 的项目根目录。
   也可将项目文件夹直接拖到 Start.cmd。不要只提取 preview.html。
2. 浏览器打开本机地址。关闭启动窗口或按 Ctrl+C 停止。此工具只读，不会触发编译、测试、批准或发布。
3. 历史项目和当前工作版可从左栏切换。点“跟随”可恢复自动跟踪当前制作阶段。
4. 右侧查看检查结果，点检查项播放。定位画面可跳到相关证据，点击放大可看原图。
   桌面/手机屏幕较窄时，点击阶段或质量检查可展开侧栏。
5. 确认已导出 GLB 或 VRM 后再查看实时变化。只修改源代码不会产生新模型。

证据说明
“版本已核验”：默认模型、报告指定的模型、显示的报告与图片均匹配该版本的清单。
这不等于通过检查。版本未确认或已过期时，结果只代表报告中的记录。
“实测画面 / 实测分帧”是项目产物；“原理演示”只用来说明检查方法，不参与评分。
“动作文件回放”是播放项目中的 VRMA，不是检测录像。项目没有记录的数据不会被补造。
“定位画面”定位相关视角或检查图，不推测报告未记录的三维坐标。
缺失阶段和未保存的检测报告不会自动生成。无法关联的模型、无蒙皮模型或无表情模型可能无法演示部分动作。

支持的项目结构
state/pipeline_state.json，state/snapshots/，build/stageN_*，build/qa/stageN/，
views/，output/；支持由当前状态声明的候选分支。VRMA 可放在项目 input、build、motions、
animations 或对应阶段 QA 目录。检查报告和图片按 Skill 既有名称发现。
版本对比默认选取邻近的其他版本，右侧为当前条目。未在清单中的其他文件不在验证范围内。

免安装说明
绿色包自带 Windows x64 Node.js 26.15.1 LTS 运行时；源码版使用本机 Node.js 22+。前端均已预编译，无需 npm、CDN、LLM、项目 node_modules 或互联网。
使用支持 WebGL 2 的现代浏览器。选择目录的界面使用 Windows 自带的系统对话框。
命令行（不需要选择目录对话框）：
runtime\node.exe --no-global-search-paths preview_server.mjs "..\..\项目根目录" --port 0 --open
仅监听本机 127.0.0.1。无需开放防火墙。不会修改旧版离线预览或任何生产文件。
原有单文件离线 HTML 依旧可直接双击使用，它不会跟踪磁盘变化。

运行时许可证见 runtime/LICENSE.txt。前端第三方许可保留在 dist/app.js 内。
