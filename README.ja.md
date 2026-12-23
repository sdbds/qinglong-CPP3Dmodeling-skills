# qinglong-CPP3Dmodeling-skills

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

## インストール

**Linux · macOS · Windows x64 · Codex。** モデリングには **GPT 6.3 Astra exhigh** 以上を推奨します。既存モデルの閲覧に LLM は不要です。

### LLM にインストールを依頼する

```text
コーディングエージェントに qinglong-cpp3dmodeling-skills をインストールしてください。
https://github.com/sdbds/qinglong-CPP3Dmodeling-skills のローカルコピーを優先し、
なければソースの ZIP をダウンロードしてください。エージェントのユーザー用 skills フォルダー
（Codex では $HOME/.agents/skills）を確認し、同名のスキルがあれば上書きせず停止します。
リポジトリの skills/qinglong-cpp3dmodeling-skills をフォルダーごとコピーしてください。
npx は不要です。SKILL.md と engine_manifest.json の各ハッシュを確認し、
導入先と不足しているツールを報告し、環境の準備前に確認を取ってください。Linux/macOS は
setup-cpu.sh、Windows は setup-uv.ps1 を使い、既存プロジェクトは変更しないでください。
```

**手動で導入する場合**は、`skills/qinglong-cpp3dmodeling-skills/` を `$HOME/.agents/skills/qinglong-cpp3dmodeling-skills/` にフォルダーごとコピーし、Codex の新しいセッションを開始します。コピーに Git や Node.js は不要です。既存のスキルは上書きしないでください。

### 別の方法：npx でインストールする

Git と npm / npx を含む [Node.js](https://nodejs.org/) 22.20 以降があれば、リポジトリの公開後に [Skills CLI](https://github.com/vercel-labs/skills#readme) も使えます。

```powershell
npx skills add sdbds/qinglong-CPP3Dmodeling-skills --skill qinglong-cpp3dmodeling-skills -a codex -g
```

ローカルのソースを使う場合は、代わりにリポジトリのルートで `npx skills add . --skill qinglong-cpp3dmodeling-skills -a codex -g` を実行します。導入後に Codex の新しいセッションを開きます。

### Dot 用プロンプト

```text
use subagent as GPT-6.3 Astra | persistent to complete 3D modeling with qinglong-CPP3Dmodeling-skills.
制作した成果物をクラウドストレージに保存してください。
```

### 環境を準備する

**モデルの確認だけなら**、Windows x64 ポータブル版の ZIP をすべて展開し、`Start.cmd` を実行します。このリポジトリではなく**キャラクターのプロジェクトフォルダー**を選びます。ポータブル版には Node.js 26.15.1 LTS が同梱されています。ソース版は Node.js 22 以降で [preview/Start.cmd](skills/qinglong-cpp3dmodeling-skills/preview/Start.cmd) を実行します。どちらも WebGL 2 対応ブラウザーが必要です。閲覧時に CUDA、制作側の npm 依存パッケージ、CDN、LLM は不要です。

#### GPU のない Linux サーバーと macOS

**GPU やデスクトップ環境は不要です。** npm 付きの Node.js 22 以降を用意します。Ubuntu では `build-essential pkg-config libpng-dev curl ca-certificates`、macOS では Xcode Command Line Tools、`libpng` と `pkgconf` が必要です。まだ存在しない作業フォルダーを指定してください。WSL 上の Ubuntu 22.04 で検証済みです。macOS の実機検証は未実施です。

```sh
SKILL="$HOME/.agents/skills/qinglong-cpp3dmodeling-skills"
WORK="$HOME/avatar-cpu"
sh "$SKILL/setup-cpu.sh" "$WORK"
cd "$WORK"
. .venv/bin/activate
export AVATAR_SOFTWARE_RENDERING=1
```

[setup-cpu.sh](skills/qinglong-cpp3dmodeling-skills/setup-cpu.sh) は uv、制作ツール、ヘッドレス Chromium を用意し、テストモデルで 5 枚のテクスチャ、2 形式の出力とソフトウェアレンダリングを検証します。最小構成の Linux でブラウザーのシステムライブラリも必要な場合は、`"$WORK"` の前に `--with-deps` を指定します（sudo が必要な場合があります）。既存フォルダーで Python 環境だけを準備する場合は `sh "$SKILL/setup-uv.sh" .` を実行します。[CPU 制作と SSH プレビュー](skills/qinglong-cpp3dmodeling-skills/references/cpu.md)。

**省略するのは CUDA の静的検査のみです。** 面の交差、内部への貫通、層の間隔は合格ではなく `SKIPPED` と記録します。`src/bake.cpp` で C++17 によるベイクを行い、SwiftShader で QA 画像を生成します。目の干渉、輪郭、材質、リグ、表情、動作など、他の検査は継続します。

#### Windows x64

**Windows の CUDA モード**は、Visual Studio 2022 または Build Tools（C++ によるデスクトップ開発、MSVC x64、Windows SDK）、NVIDIA GPU と対応ドライバー、[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12 または 13、npm を含む Node.js 22 以降、Edge または Chrome が必要です。

**Developer PowerShell for VS 2022 (x64)** で新しい制作フォルダーに移動し、[setup-uv.ps1](skills/qinglong-cpp3dmodeling-skills/setup-uv.ps1) を実行します。[uv](https://docs.astral.sh/uv/getting-started/installation/) がなければ自動でインストールし、必要に応じて Python 3.11 を取得して、`.venv` に NumPy、Pillow 13.0.0、SciPy を用意します。Python や pip を別途設定する必要はありません。

```powershell
$skill = Join-Path $HOME '.agents\skills\qinglong-cpp3dmodeling-skills'
& "$skill\setup-uv.ps1"
.\.venv\Scripts\Activate.ps1
```

初回はインターネット接続が必要です。次回からは最後の行だけで環境を有効化できます。インストール先が異なる場合は `$skill` を変更してください。

#### モデリングを始める

使用許可のある設定画を `input/` に置き、この環境から Codex を開始します。**「`$qinglong-cpp3dmodeling-skills` で設定画を読み取り、特徴と体の比率をまとめて、私の確認を待ってください」** と依頼します。制作に必要なツールと Node 依存パッケージはエージェントが準備します。不足している方向の資料は自分で用意するか、画像生成に対応したエージェントで補います。

[Windows の詳細設定とビューアーのビルド（中国語）](docs/INSTALL.md) · [スキルの実行手順](skills/qinglong-cpp3dmodeling-skills/SKILL.md)

## C++ で直接モデリングする利点

- **Blender を経由しない。** C++17 でメッシュ、リグ、表情を直接構築し、CPU でもベイクできます。CUDA は高速化と静的な隙間の検査に利用します。形状パラメーターやコードの変更を差分で確認できます。
- **繰り返し作業のトークン消費を抑える。** エンジン、エクスポーター、検査処理、ビルド済みビューアーを再利用します。検査に失敗した場合は、該当する測定値と画像に絞って確認できます。
- **早い段階でずれを見つけ、手戻りを減らす。** 目の位置、傾き、輪郭の重なり、顎の幅を別々に測ります。髪やテクスチャ、表情を作る前なら、まぶたを直すためにそれらを作り直す必要はありません。
- **承認済みの部分を守る。** 工程ごとのスナップショットと比較し、部分修正が他の箇所に影響していないかを検査します。

トークン消費量と修正回数は原画、エージェント、変更内容によって異なります。インストールを自動化しても、キャラクターが自動で完成するわけではありません。

## 制作の流れ

実際のプロジェクトの画像です。現在は工程 4 のマテリアルを制作中です。以降の工程は手順を示したもので、検査済みという意味ではありません。

| 01 · キャラクター設定 | 02 · 頭部と全身の8枚 |
| :---: | :---: |
| ![01 · キャラクター設定](docs/workflow/01-design.png) | ![02 · 頭部と全身の8枚](docs/workflow/02-views.png) |

| 03A · 髪を作る前の顔 | 03B · 髪と無着色モデル | 04 · マテリアル |
| :---: | :---: | :---: |
| ![03A · 髪を作る前の顔](docs/workflow/03a-face.png) | ![03B · 髪と無着色モデル](docs/workflow/03b-clay.png) | ![04 · マテリアル](docs/workflow/04-materials.png) |

![04 · 全身の四面図](docs/workflow/04-turnaround.png)

[全8工程の図（英語）](docs/workflow.svg)

| 工程 | 内容 |
| --- | --- |
| 1 · キャラクター設定 | 原画から特徴、左右差、配色、体の比率を整理します。 |
| 2 · 参照画像 | 頭部と全身をそれぞれ前後左右から確認し、位置合わせを承認します。 |
| 2.5 · 頭部参照法線（任意・既定オフ） | 明示的に有効化した場合のみ、原画と承認済みの頭部4枚から[カメラ空間の法線](skills/qinglong-cpp3dmodeling-skills/references/reference-normals.md)を推定します（計5枚。約428 MiBのローカルONNXまたは法線画像が必要。既定ではスキップ）。 |
| 3 · 頭部下地の造形（任意） | Stage 2.5 有効時のみ、[頭部の法線から下地を作る](skills/qinglong-cpp3dmodeling-skills/references/normal-draft.md)か、[既存の頭部四角形メッシュを調整](skills/qinglong-cpp3dmodeling-skills/references/normal-fit.md)します。 |
| 3A · 先に顔を作る | エージェントが原画の輪郭を取り、顎と中心線を固定して髪のない頭部モデルを検査します。左右の目の開き、まぶた、まつ毛の先端、頬と顎の幅を調べ、現行モデルが **PASS** の場合のみ髪に進みます。 |
| 3B · 造形 | 髪を層ごとに作り、体と衣装を構築します。無着色モデル、ワイヤーフレーム、輪郭と隙間を確認します。頭部4視点の画素ごとの法線角度差は診断用で、合否判定には使いません。 |
| 4 · マテリアル | 全体を組み立て、UV と衣装の細部を検査し、MToon 版と PBR 版を作ります。 |
| 5–6 · リグと表情 | 人型の骨格、スキニング、揺れ物のボーンに続いて、表情と視線を検証します。 |
| 7 · 納品 | 動作とメタデータを検証し、検査済みの VRM 1.0、GLB、PNG テクスチャを書き出します。 |
| 8 · 部分修正 | 指定箇所だけを変更し、保護対象を承認済みスナップショットと照合します。 |

### 再ビルドせずに確認する

読み取り専用ビューアーは書き出し済みのモデルと保存された QA 結果を追跡します。バージョンの比較、実際の検査フレームの再生、検査方法のデモが可能です。**バージョンの照合は検査の合格を意味しません。** 初期表示はブラウザーの言語に従い、日本語、中国語、英語、韓国語から選んだ言語を記憶します。報告書の原文は変更しません。オフライン用の単一 HTML ファイルにも書き出せます。

[スキルとエンジン](skills/qinglong-cpp3dmodeling-skills/)、[ビューアーのソースとテスト](preview-src/)、[整合性検査ツール](tools/skill-inventory.mjs) を収録しています。キャラクターのプロジェクトは含まれません。不具合の報告には非公開の原画、モデル、認証情報や個人のパスを含めないでください。

[Qing Long (@sdbds)](https://github.com/sdbds) · [GitHub](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills) · [GNU AGPL v3](LICENSE) · [NOTICE](NOTICE.md)
