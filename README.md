<div align="center">

<img src="src/desktop/MamboTTS.App/Assets/app_icon.png" width="92" alt="MamboTTS Live" />

<h1>MamboTTS Live</h1>

<p>零 Python 依赖的 Windows 本地实时语音播报客户端（WinUI 3 + Go + ONNX Runtime CUDA）</p>

<p>
  <img src="https://img.shields.io/badge/Windows-10%2F11_x64-1C1917?style=flat-square" alt="Windows" />
  <img src="https://img.shields.io/badge/UI-WinUI_3_%2F_.NET_10-1C1917?style=flat-square" alt="WinUI 3" />
  <img src="https://img.shields.io/badge/Engine-Go_%2B_ONNX_Runtime_CUDA-1C1917?style=flat-square" alt="Go + ONNX Runtime" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1C1917?style=flat-square" alt="MIT License" /></a>
</p>

<p>
  <a href="#功能特点">功能特点</a> &bull;
  <a href="#快速开始">快速开始</a> &bull;
  <a href="#模型与运行库">模型与运行库</a> &bull;
  <a href="#架构与性能">架构与性能</a> &bull;
  <a href="#从源码构建与打包">从源码构建</a> &bull;
  <a href="#文档导航">文档导航</a>
</p>

</div>

**MamboTTS Live** 是一款面向游戏连麦、直播互动与日常桌面场景的**本地实时 TTS（文本转语音）播报工具**。它基于 GPT-SoVITS v4 导出的 ONNX 模型，使用 **C# / WinUI 3** 构建原生 Fluent 界面，底层由 **纯 Go（无 CGO、无 Python）** 直接调用 **ONNX Runtime C API v19 + CUDA** 完成 GPU 推理，并通过双私有命名管道与 WASAPI 低延迟播报。

---

## 功能特点

- **纯本地、零 Python 依赖**：无需配置 Python / Conda / PyTorch；便携版采用 `.NET 10 + Windows App SDK 1.8` 自包含打包，解压后根目录仅保留启动器与说明文件。
- **实时播报与紧凑浮窗**：
  - 主界面支持实时播报队列（`1 播报 + 5 待播`、下一条插队、撤回编辑、暂停/跳过/全部停止、单条预取）。
  - 全局快捷键（默认 `Alt+Q`，可在设置自定义）随时在游戏或任意窗口上方唤起无边框单行圆角浮窗，支持 `Enter` 发送并还原焦点、`Ctrl+Enter` 连续发送、`Ctrl+↑/↓` 翻阅历史草稿。
- **中英混读与自定义发音词典**：纯 Go 实现的中英文 G2P 前端（支持英文缩写、驼峰/复合词拆词、规则 LTS 兜底），配合 SQLite 本地发音词典实现单遍非递归替换。
- **系统托盘与低侵入通知**：关闭主窗口可隐藏至托盘持续播报，支持 `--minimized` 静默开机自启；音频输出支持任意 WASAPI 设备（含 Wave Link / Voicemeeter 等虚拟声卡）。
- **独立首次环境配置与多源断点续传**：
  - 首次启动自动校验模型包与 CUDA 运行库；
  - 内置 **ModelScope（国内推荐）/ HF-Mirror / Hugging Face** 三源清单，支持 HTTP Range 断点续传、SHA-256 校验与自动回退；
  - 缺失 CUDA 运行库时可自动从官方 PyPI（优先清华镜像）拉取 `onnxruntime-gpu 1.19.2` 与 NVIDIA CUDA 12 / cuDNN 9 DLL。
- **隐私与更新克制**：所有合成与历史记录均在本机完成；启动自动检查更新默认关闭（可在「设置 → 常规」中开启，或于「帮助与关于」手动检查）。

---

## 系统要求

| 项目 | 要求 |
| :--- | :--- |
| 操作系统 | Windows 10 (19041+) / 推荐 Windows 11 x64 |
| 显卡 | NVIDIA GPU（支持 CUDA 12.x 驱动，推荐显存 ≥ 8 GB） |
| 磁盘空间 | 首次下载与解压建议预留 ≥ 6 GB（本体约 0.24 GB，拆分模型包解压后约 2.76 GB） |
| 网络 | 仅首次在线下载模型/运行库需联网，日常推理完全离线 |

---

## 快速开始

### 便携绿色版

1. 下载并解压 `MamboTTS-Live-v*-win-x64-portable.zip`（根目录仅含 `MamboTTS.exe`、`portable.flag`、`README-便携版说明.txt` 与 `app\`）。
2. 双击根目录 **`MamboTTS.exe`** 启动。
   > 若首次运行弹出 Windows SmartScreen「Windows 已保护你的电脑」提示，点击「更多信息」→「仍要运行」即可。
3. 首次启动会自动进入「**首次环境配置**」独立页面：
   - **已有本机目录**：直接选择模型包目录与 `onnxruntime.dll` 所在目录；
   - **全新机器**：保持默认的 **ModelScope 国内源**，点击「**下载缺失资源**」，即可自动拉取模型包与 CUDA 运行库并校验 SHA-256。
4. 完成后点击「**保存并进入主界面**」，待引擎预热就绪即可输入文字播报。

### 常用快捷键

| 场景 | 快捷键 | 说明 |
| :--- | :--- | :--- |
| 全局唤起 | `Alt + Q`（可自定义） | 唤起 / 隐藏屏幕底部紧凑输入浮窗 |
| 浮窗输入 | `Enter` | 发送播报并隐藏浮窗，自动归还焦点给游戏/原窗口 |
| 浮窗连发 | `Ctrl + Enter` | 连续发送并保持浮窗焦点 |
| 浮窗换行 | `Shift + Enter` | 插入换行 |
| 浮窗历史 | `Ctrl + ↑ / ↓` | 翻阅最近历史记录（保留未发送草稿） |
| 浮窗关闭 | `Esc` 或失焦 | 隐藏浮窗并保留当前草稿 |

---

## 模型与运行库

模型已按 **Phase 1 拆分结构** 组织为「共享基模包 + 轻量角色包」，并同步托管于双平台（总下载量约 1.92 GB）：

| 平台 | 模型仓库 | `resource_manifest.json` 在线清单 |
| :--- | :--- | :--- |
| **ModelScope（国内推荐）** | https://www.modelscope.cn/models/tonyall/MamboTTS-Live-Models | [manifest (MS)](https://www.modelscope.cn/models/tonyall/MamboTTS-Live-Models/resolve/master/resource_manifest.json) |
| **Hugging Face** | https://huggingface.co/tony-all/MamboTTS-Live-Models | [manifest (HF)](https://huggingface.co/tony-all/MamboTTS-Live-Models/resolve/main/resource_manifest.json) |
| **HF-Mirror（国内镜像）** | https://hf-mirror.com/tony-all/MamboTTS-Live-Models | [manifest (HF-Mirror)](https://hf-mirror.com/tony-all/MamboTTS-Live-Models/resolve/main/resource_manifest.json) |

### 目录构成

```text
models/
├── shared-v4/                 # 共享基模（roberta / sovits_encp / hifigan / lexicon，~1.34 GB）
└── voices/
    └── manbo/                 # 曼波角色包（cfm_step + FP16 去重 gpt_weights.bin + ref/ + manifest.json，~1.42 GB）
```

---

## 架构与性能

```text
MamboTTS.exe (WinUI 3 / C# / .NET 10 + WASAPI)
   ├── Control Pipe (gRPC over Windows Named Pipe) ──► MamboCore.exe (Go 控制面)
   └── Audio Pipe   (64-byte Binary PCM Frames)    ◄── MamboWorker.exe (Go + ORT C API v19 + CUDA)
```

- **进程隔离**：通过 Windows Job Object（`KILL_ON_JOB_CLOSE`）托管子进程生命周期；卸载引擎可完全释放 GPU 显存。
- **实测基准（RTX 5070 Ti，48 kHz 输出，详细见 [M4-BENCHMARK.md](docs/M4-BENCHMARK.md)）**：
  - 32 步 CFM：RTF ≈ `0.75 – 0.78`
  - **16 步 CFM（默认推荐）**：RTF ≈ `0.59`
  - 8 步 CFM（极速）：RTF ≈ `0.45`（首包 ~944 ms）

---

## 从源码构建与打包

### 前置工具
- Windows 10/11 x64
- [.NET 10 SDK](https://dotnet.microsoft.com/)
- [Go 1.24+](https://go.dev/)
- *(可选)* [Inno Setup 6](https://jrsoftware.org/isinfo.php)（用于编译 `setup.exe` 安装包）

### 构建与测试

```powershell
# 1. 开发构建（输出到 out\）
pwsh -File scripts/build.ps1

# 2. 运行自动化回归测试（队列、词典、SQLite、更新检查与路径校验）
dotnet run --project tests/MamboTTS.M6Tests/MamboTTS.M6Tests.csproj

# 3. 打包自包含便携版 ZIP（若已装 Inno Setup 6 会同步生成 setup.exe）
pwsh -File scripts/package.ps1 -Version 1.0.0
```

---

## 文档导航

- [设计基线总览](docs/README.md)
- [产品需求文档 (PRD)](docs/PRD.md)
- [系统架构](docs/ARCHITECTURE.md)
- [进程通信契约 (IPC)](docs/IPC.md)
- [模型导出与推理管线](docs/INFERENCE.md)
- [音频播放规范](docs/AUDIO.md)
- [界面与交互规范](docs/UI.md)
- [打包、分发与更新规范](docs/PACKAGING.md)
- [开发路线](docs/ROADMAP.md) & [验收矩阵](docs/ACCEPTANCE.md)

## 致谢与许可

- 本项目基于 [MIT License](LICENSE) 开源。
- 语音合成模型架构参考 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)，音色权重与原版桌面体验致敬 [Tsukimisaka/MamboTTS](https://github.com/Tsukimisaka/MamboTTS)。
