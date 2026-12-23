# qinglong-CPP3Dmodeling-skills

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

## 설치

**Linux · macOS · Windows x64 · Codex 기준.** 모델링에는 **GPT 6.3 Astra exhigh** 이상을 권장합니다. 기존 모델을 보는 데는 LLM이 필요하지 않습니다.

### LLM에 설치 맡기기

```text
코딩 에이전트에 qinglong-cpp3dmodeling-skills를 설치해 주세요.
https://github.com/sdbds/qinglong-CPP3Dmodeling-skills 의 로컬 사본을 먼저 찾고,
없으면 저장소의 소스 ZIP을 다운로드하세요. 현재 에이전트의 사용자용 skills 폴더
(Codex 기본값: $HOME/.agents/skills)를 확인하고 같은 이름의 스킬이 있으면 중단하세요.
저장소의 skills/qinglong-cpp3dmodeling-skills 폴더 전체를 복사하세요. npx는 필요 없습니다.
SKILL.md와 engine_manifest.json에 기록된 파일 해시를 확인하고 설치 위치와 누락된 도구를
알려 주세요. 확인을 받은 뒤 Linux/macOS는 setup-cpu.sh, Windows는 setup-uv.ps1로
새 환경을 준비하세요. 기존 프로젝트는 변경하지 마세요.
```

**직접 설치:** `skills/qinglong-cpp3dmodeling-skills/` 폴더 전체를 `$HOME/.agents/skills/qinglong-cpp3dmodeling-skills/` 경로에 복사하고 새 Codex 세션을 여세요. 복사할 때는 Git이나 Node.js가 필요하지 않습니다. 기존 설치는 덮어쓰지 마세요.

### 선택 사항: npx로 설치하기

Git과 npm / npx를 포함한 [Node.js](https://nodejs.org/) 22.20 이상이 있다면 저장소 공개 후 [Skills CLI](https://github.com/vercel-labs/skills#readme)로도 설치할 수 있습니다.

```powershell
npx skills add sdbds/qinglong-CPP3Dmodeling-skills --skill qinglong-cpp3dmodeling-skills -a codex -g
```

로컬 소스를 사용하려면 위 명령 대신 저장소 루트에서 `npx skills add . --skill qinglong-cpp3dmodeling-skills -a codex -g` 명령을 실행하세요. 설치 후 새 Codex 세션을 여세요.

### Dot 사용 프롬프트

```text
use subagent as GPT-6.3 Astra | persistent to complete 3D modeling with qinglong-CPP3Dmodeling-skills.
제작한 결과물을 클라우드 드라이브에 저장하세요.
```

### 실행 환경 준비

**모델을 보기만 한다면** Windows x64 포터블 ZIP 전체를 풀고 `Start.cmd`를 실행하세요. 이 저장소가 아니라 **캐릭터 프로젝트 폴더**를 선택하세요. 포터블 버전에는 Node.js 26.15.1 LTS가 포함되어 있습니다. 소스 버전은 Node.js 22 이상에서 [preview/Start.cmd](skills/qinglong-cpp3dmodeling-skills/preview/Start.cmd)를 실행하세요. 두 버전 모두 WebGL 2 지원 브라우저가 필요합니다. 미리보기에는 CUDA, 캐릭터 프로젝트의 npm 패키지, CDN, LLM이 필요하지 않습니다.

#### GPU 없는 Linux 서버와 macOS

**GPU나 데스크톱 환경이 필요하지 않습니다.** npm이 포함된 Node.js 22 이상을 준비하세요. Ubuntu는 `build-essential pkg-config libpng-dev curl ca-certificates`, macOS는 Xcode Command Line Tools, `libpng`, `pkgconf`가 필요합니다. 아직 존재하지 않는 작업 폴더를 지정하세요. WSL의 Ubuntu 22.04에서 확인했으며 macOS 기기에서는 아직 검증하지 않았습니다.

```sh
SKILL="$HOME/.agents/skills/qinglong-cpp3dmodeling-skills"
WORK="$HOME/avatar-cpu"
sh "$SKILL/setup-cpu.sh" "$WORK"
cd "$WORK"
. .venv/bin/activate
export AVATAR_SOFTWARE_RENDERING=1
```

[setup-cpu.sh](skills/qinglong-cpp3dmodeling-skills/setup-cpu.sh)는 uv, 제작 도구와 헤드리스 Chromium을 준비하고 테스트 모델로 텍스처 5장, 두 가지 형식의 내보내기와 소프트웨어 렌더링을 검증합니다. 최소 설치 Linux에서 브라우저 시스템 라이브러리도 필요하면 `"$WORK"` 앞에 `--with-deps`를 추가하세요(sudo 필요 가능). 기존 폴더에서 Python 환경만 준비하려면 `sh "$SKILL/setup-uv.sh" .`를 실행하세요. [CPU 제작 및 SSH 미리보기](skills/qinglong-cpp3dmodeling-skills/references/cpu.md).

**CUDA 정적 검사만 건너뜁니다.** 표면 교차, 내부 관통, 레이어 간격은 통과가 아닌 `SKIPPED`로 표시합니다. C++17로 `src/bake.cpp`에서 텍스처를 굽고 SwiftShader로 QA 이미지를 렌더링합니다. 눈 간격, 윤곽, 재질, 리깅, 표정, 동작 등 다른 검사는 그대로 실행합니다.

#### Windows x64

**Windows CUDA 모드**에는 Visual Studio 2022 또는 Build Tools(C++를 사용한 데스크톱 개발, MSVC x64, Windows SDK), NVIDIA GPU와 호환 드라이버, [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12 또는 13, npm을 포함한 Node.js 22 이상, Edge 또는 Chrome이 필요합니다.

**Developer PowerShell for VS 2022 (x64)** 에서 새 캐릭터 작업 폴더로 이동해 [setup-uv.ps1](skills/qinglong-cpp3dmodeling-skills/setup-uv.ps1)을 실행하세요. [uv](https://docs.astral.sh/uv/getting-started/installation/)가 없으면 자동으로 설치하며 필요에 따라 Python 3.11을 내려받아 `.venv`에 NumPy, Pillow 13.0.0, SciPy를 준비합니다. Python이나 pip를 따로 설정할 필요가 없습니다.

```powershell
$skill = Join-Path $HOME '.agents\skills\qinglong-cpp3dmodeling-skills'
& "$skill\setup-uv.ps1"
.\.venv\Scripts\Activate.ps1
```

처음 설정할 때는 인터넷 연결이 필요합니다. 다음부터는 마지막 줄만 실행해 환경을 활성화하세요. 설치 경로가 다르면 `$skill`을 수정하세요.

#### 모델링 시작

사용 권한이 있는 설정화를 `input/`에 넣고 이 환경에서 Codex를 시작하세요. **“`$qinglong-cpp3dmodeling-skills`로 설정화를 읽고 캐릭터의 특징과 신체 비율부터 정리한 뒤 내 승인을 기다려 줘.”** 라고 요청하세요. 에이전트가 제작에 필요한 프로젝트 도구와 Node 의존성을 준비합니다. 부족한 각도의 이미지는 직접 제공하거나 이미지 생성이 가능한 에이전트로 보완하세요.

[Windows 상세 설정 및 뷰어 빌드 방법(중국어)](docs/INSTALL.md) · [스킬 실행 절차](skills/qinglong-cpp3dmodeling-skills/SKILL.md)

## C++로 직접 모델링하는 이유

- **Blender를 거치지 않습니다.** C++17로 메시, 리그와 표정을 직접 만들고 CPU로도 텍스처를 구울 수 있습니다. CUDA는 연산 가속과 정적 간격 검사에 사용합니다. 형태를 결정하는 매개변수와 소스 코드의 변경 내역을 비교할 수 있습니다.
- **반복 작업의 토큰 사용량을 줄입니다.** 캐릭터마다 엔진, 내보내기 도구, 검사 코드와 뷰어를 다시 작성할 필요가 없습니다. 검사에 실패한 항목의 측정값과 근거 이미지만 골라 볼 수 있습니다.
- **오차를 일찍 찾아 재작업을 줄입니다.** 눈의 위치와 기울기, 윤곽이 겹치는 정도, 턱 너비를 구분해 측정합니다. 머리카락과 텍스처, 표정을 만들기 전에 눈꺼풀을 고치면 이후 작업을 되풀이하지 않아도 됩니다.
- **승인된 부분을 보호합니다.** 단계별 스냅샷과 비교해 부분 수정이 다른 부위까지 바꾸지 않았는지 확인합니다.

실제 토큰 사용량과 수정 횟수는 원화, 에이전트와 요청에 따라 달라집니다. 설치가 자동화된다고 해서 캐릭터까지 한 번에 완성되는 것은 아닙니다.

## 제작 과정

실제 프로젝트의 단계별 이미지입니다. 현재 4단계 재질 작업을 진행하고 있습니다. 이후 단계는 작업 순서를 설명한 것이며 이 캐릭터의 검사 결과가 아닙니다.

| 01 · 캐릭터 설정 | 02 · 참조 이미지 8장 |
| :---: | :---: |
| ![01 · 캐릭터 설정](docs/workflow/01-design.png) | ![02 · 참조 이미지 8장](docs/workflow/02-views.png) |

| 03A · 머리카락 제작 전 얼굴 | 03B · 머리카락과 기본 조형 | 04 · 재질 |
| :---: | :---: | :---: |
| ![03A · 머리카락 제작 전 얼굴](docs/workflow/03a-face.png) | ![03B · 머리카락과 기본 조형](docs/workflow/03b-clay.png) | ![04 · 재질](docs/workflow/04-materials.png) |

![04 · 전신 정투영 4면도](docs/workflow/04-turnaround.png)

[8단계 전체 흐름도(영문)](docs/workflow.svg)

| 단계 | 작업 내용 |
| --- | --- |
| 1 · 캐릭터 설정 | 원화에서 주요 특징과 좌우 비대칭, 색상, 신체 비율을 정리합니다. |
| 2 · 참조 이미지 | 머리와 전신을 각각 앞뒤와 좌우에서 보고 정렬 상태를 확인한 뒤 승인합니다. |
| 2.5 · 머리 참조 법선 (선택, 기본 꺼짐) | 명시적으로 활성화한 경우에만 원화와 승인된 머리 뷰 4장에서 [카메라 공간 법선](skills/qinglong-cpp3dmodeling-skills/references/reference-normals.md)을 추정합니다(총 5장; 약 428 MiB 로컬 ONNX 또는 법선 맵 필요, 기본값은 건너뜀). |
| 3 · 머리 초벌 모델 (선택) | Stage 2.5 활성화 시 [머리 법선으로 초벌 모델을 만들거나](skills/qinglong-cpp3dmodeling-skills/references/normal-draft.md) [기존 머리 사각형 메시를 조정](skills/qinglong-cpp3dmodeling-skills/references/normal-fit.md)합니다. |
| 3A · 얼굴 우선 | 에이전트가 원화의 윤곽을 추출하고 턱과 중심선을 고정해 머리카락이 없는 실제 얼굴 모델을 검사합니다. 양쪽 눈의 모양, 눈꺼풀, 속눈썹 끝과 볼 및 턱의 너비를 확인합니다. 현재 모델이 **PASS** 일 때만 머리카락을 만듭니다. |
| 3B · 조형 | 머리카락을 층별로 만들고 몸과 의상을 구성합니다. 채색 전 모델, 와이어프레임, 외곽선과 간격을 살펴봅니다. 머리 4방향 뷰의 픽셀별 법선 각도 차이는 진단용이며 통과 여부에 영향을 주지 않습니다. |
| 4 · 재질 | 모델을 조립하고 UV와 의상 세부 요소를 검사해 MToon 버전과 PBR 버전을 만듭니다. |
| 5–6 · 리깅과 표정 | 휴머노이드 골격, 스키닝, 스프링 본을 검사한 뒤 표정과 시선을 확인합니다. |
| 7 · 납품 | 동작과 메타데이터를 검증해 검사를 통과한 VRM 1.0, GLB, PNG 텍스처를 내보냅니다. |
| 8 · 부분 수정 | 지정한 부분만 바꾸고 보호 대상은 승인된 스냅샷과 대조합니다. |

### 다시 빌드하지 않고 검토하기

읽기 전용 뷰어는 내보낸 모델과 저장된 QA 결과의 변화를 추적합니다. 버전을 비교하고 실제 검사 프레임이나 검사 원리를 설명하는 시연을 재생할 수 있습니다. **버전 확인은 검사 통과를 뜻하지 않습니다.** 기본 언어는 브라우저 설정을 따르며 한국어, 중국어, 일본어, 영어 중 직접 선택한 언어를 기억합니다. 보고서 원문은 바꾸지 않습니다. 오프라인에서 열 수 있는 단일 HTML 내보내기도 지원합니다.

이 저장소에는 [스킬과 엔진](skills/qinglong-cpp3dmodeling-skills/), [뷰어 소스 및 테스트](preview-src/), [무결성 검사 도구](tools/skill-inventory.mjs)가 포함되며 캐릭터 프로젝트는 포함되지 않습니다. 문제를 신고할 때는 비공개 원화, 모델 파일, 인증 정보와 개인 경로를 제외해 주세요.

[Qing Long (@sdbds)](https://github.com/sdbds) · [GitHub](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills) · [GNU AGPL v3](LICENSE) · [NOTICE](NOTICE.md)
