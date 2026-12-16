# dub-studio (Agent Skill)

本地全流程 AI 视频配音、防溢出安全宽中文字幕压制与 **AI 抽帧视觉质检** 技能包（支持 Apple Silicon Mac / Linux CUDA）。

End-to-end local AI video dubbing, orientation-aware safe-width Chinese ASS subtitling, and deterministic + visual QA pipeline packaged as an Agent Skill.

## 核心特性

- **高精度无幻觉语音识别**：Apple Silicon 上自动使用 **Parakeet TDT 0.6B v3 (MLX)**（比 Whisper 快 15 倍、无结尾 `"Thank you."` 幻觉）；非 Mac 或中日文源视频自动回退到 `faster-whisper`。
- **杜绝中英混读的声音克隆**：使用 **VoxCPM2 独立音色克隆模式（`reference_wav_path`）** + 统一说话人参考片段 + `retry_badcase=True`，从根源解决跨语种配音串味/中英混杂问题，支持 `--only seg-0003` 单句重合成。
- **永不溢出的安全宽字幕**：自动识别视频比例（**9:16 竖屏** / **16:9 横屏** / **1:1 方屏**），按视觉宽度严格控行（竖屏 ≤ 12 字且避开抖音/小红书底部 UI，横屏 ≤ 20 字），配合 **Qwen3-ForcedAligner-0.6B** 精准对齐配音后的中文时间轴，通过 `libass` FFmpeg 烧录高颜值 `.ass` 字幕（可选 `--bilingual` 双语）。
- **AI 生成 → 质检 → 自动修复闭环**：内置 `qa` 模块自动检查单行宽度、语速（CPS）、时间轴重叠、音频响度（LUFS），并抽取最宽字幕与关键帧截图供 AI 直接看图验收。

## 安装方式

### 1. 安装为 Agent Skill

```bash
git clone https://github.com/lililili2587/dub-studio.git ~/.agents/skills/dub-studio
```

### 2. 一键初始化本地运行环境

```bash
bash ~/.agents/skills/dub-studio/scripts/setup.sh
```

> 依赖 `uv` 与带 `libass` 的 `ffmpeg`（macOS 可通过 `brew install ffmpeg` 安装）。如果你本机已安装 YouDub-Desktop，脚本会自动检测并复用已下载的本地模型，无需重复下载。

### 3. 检查环境

```bash
python3 ~/.agents/skills/dub-studio/scripts/dub_studio.py doctor
```

## 快速使用

安装为 Skill 后，直接在 AI 对话中把视频路径发给 Agent：

> “帮我用 dub-studio 给 `/path/to/video.mp4` 配音加中文字幕并抽帧质检”

或手动通过 CLI 分步运行：

```bash
# 1. 人声/BGM 分离 + 语音识别
python3 scripts/dub_studio.py prepare video.mp4 --out ./work

# 2. 翻译配音稿（可用本地 Ollama，或直接手动/让 AI 润色 ./work/script.json）
python3 scripts/dub_studio.py translate ./work --model qwen4:35b-a3b

# 3. 配音合成 + 强制对齐 + ASS 压制 + 质检抽帧
python3 scripts/dub_studio.py build ./work

# 单句重合成（无需整条重跑）
python3 scripts/dub_studio.py tts ./work --only seg-0003
python3 scripts/dub_studio.py subtitle ./work
python3 scripts/dub_studio.py render ./work
python3 scripts/dub_studio.py qa ./work
```

## 目录结构

```text
dub-studio/
├── SKILL.md                 # Agent Skill 主指令（渐进式加载）
├── README.md
├── LICENSE
└── scripts/
    ├── setup.sh             # 一键环境安装脚本
    ├── dub_studio.py        # 主控 CLI（doctor / prepare / translate / tts / subtitle / render / qa / build）
    ├── config.py            # 自动探测设备、字体、libass FFmpeg 与模型路径
    ├── asr_worker.py        # Parakeet TDT v3 (MLX) + faster-whisper 自动回退
    ├── audio_workers.py     # Demucs + VoxCPM2 独立音色克隆 + Qwen3-ForcedAligner
    ├── subtitles.py         # 中文视觉宽度断句 + ASS/SRT 生成器
    └── qa.py                # 规则硬校验 + 最宽字幕/关键帧抽图
```

## 环境变量（可选）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `DUB_STUDIO_HOME` | `~/.dub-studio` | 虚拟环境与模型存储根目录 |
| `DUB_STUDIO_FFMPEG` | 自动探测 | 指定带 `libass` 的 `ffmpeg` 路径 |
| `DUB_STUDIO_DEVICE` | 自动探测 (`mps`/`cuda`/`cpu`) | 强制指定推理设备 |
| `DUB_STUDIO_FONT` | 自动探测 | 自定义字幕字体名称 |
| `DUB_STUDIO_OLLAMA_URL` | `http://127.0.0.1:11434/v1` | 本地 Ollama 接口地址 |
| `DUB_STUDIO_OLLAMA_MODEL` | `qwen4:35b-a3b` | 本地 Ollama 默认翻译模型 |

## License

MIT
