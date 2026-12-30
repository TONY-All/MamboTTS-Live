# 打包、分发与更新规范（M7 · 已定案）

[文档首页](README.md) · [开发路线](ROADMAP.md) · [工程规范](DEVELOPMENT.md)

本文记录 M7（安装、分发、首次引导、卸载与更新）经确认的正式方案。

## 1. 交付形态与系统要求

| 项目 | 已定方案 |
|---|---|
| 交付形态 | **双形态**：① Inno Setup 传统安装包（支持安装向导、开始菜单/桌面快捷方式、控制面板卸载）；② 便携绿色 ZIP（根目录含 `portable.flag`，解压即用） |
| 运行时打包 | **Self-Contained 自包含**（`.NET 10` + `Windows App SDK 1.8` 随包分发，最终用户无需额外安装运行时） |
| 模型与 CUDA 运行库 | **与程序本体分离**：安装包与便携包仅含轻量程序本体，不内嵌 ~3.4 GB ONNX 模型与 ~1.5 GB ORT/CUDA DLL |
| 最低系统要求 | Windows 10 19041+（推荐 Windows 11 x64）+ 支持 CUDA 12.x 驱动的 NVIDIA GPU |
| 代码签名 | 暂不购买商用代码签名证书；在发布说明中明确标注首次运行的 Windows SmartScreen 处理方式 |

## 2. 目录与路径策略

- **便携模式**：启动时检测程序同目录是否存在 `portable.flag`。若存在，默认数据根目录为 `<程序目录>\`（`data/settings.json`、`data/mambo_live.db`、`models/manbo-v4`、`runtime/`）。
- **安装模式**：默认数据根目录为 `%LocalAppData%\MamboTTS-Live\`。
- **自定义大容量磁盘**：允许用户在首次引导页或设置中将「模型包目录」与「ORT/CUDA 运行库目录」指向任意盘符（如 `<自定义磁盘>\MamboTTS-Models\`），不强制占用系统盘。

## 3. 首次启动资源引导

启动时自动校验模型包目录（`manifest.json` 与 6 个 v4 ONNX 文件）以及运行库目录（`onnxruntime.dll`）：
- 若均已就绪，直接进入「实时播报」页并异步预热；
- 若缺失，展示内嵌的**资源配置引导页**，同时支持：
  1. **指定本机已有目录**：选择已下载好的模型包目录或运行库目录，即时校验并保存；
  2. **在线清单下载**：输入或选择可配置的清单 URL（支持 GitHub Release / HF 镜像 / 自定义直链），支持下载进度、SHA-256 完整性校验与自动解压。

## 4. 卸载与更新

- **卸载数据留存**：Inno Setup 卸载向导默认弹出确认对话框询问「是否保留历史记录、发音词典与应用设置？」，用户选择保留则仅删除程序文件。
- **版本更新检查**：
  - 设置 → 常规提供「启动时自动检查更新」开关，**默认关闭**（`AutoCheckUpdates = false`）；
  - 开启后启动时静默请求 GitHub Releases API 检查新版本，仅提示并由用户手动确认前往下载，不做强制静默覆盖；
  - 无论是否开启自动检查，均可在「帮助与关于」页随时点击「手动检查更新」。

## 5. 官方模型托管仓库（Phase 1 拆分版）

模型已拆分为共享基模包（`mambotts-shared-v4.zip`，898.98 MB）与曼波角色包（`mambotts-voice-manbo-v4.zip`，1,063.31 MB，含 FP16 去重 `gpt_weights.bin`），并同步托管至双平台：

- **ModelScope（魔搭 · 国内推荐）**：`https://www.modelscope.cn/models/tonyall/MamboTTS-Live-Models`
  - 在线清单直链：`https://www.modelscope.cn/models/tonyall/MamboTTS-Live-Models/resolve/master/resource_manifest.json`
- **Hugging Face**：`https://huggingface.co/tony-all/MamboTTS-Live-Models`
  - 在线清单直链：`https://huggingface.co/tony-all/MamboTTS-Live-Models/resolve/main/resource_manifest.json`
- **HF-Mirror（国内镜像）**：`https://hf-mirror.com/tony-all/MamboTTS-Live-Models`
  - 在线清单直链：`https://hf-mirror.com/tony-all/MamboTTS-Live-Models/resolve/main/resource_manifest.json`
