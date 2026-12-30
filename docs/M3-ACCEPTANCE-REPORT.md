# M0–M3 阶段验收报告（首个可试用版本）

**日期**：2026-12-29  
**仓库路径**：仓库根目录（`.`）  
**构建产物**：`out/MamboTTS.exe`（及同目录 `MamboCore.exe`、`MamboWorker.exe`、`MamboMockWorker.exe`）  
**测试环境**：Windows 11 x64 · Go 1.27.5 · .NET SDK 10.0.301 · Windows App SDK 1.8.260317003 · NVIDIA GeForce RTX 5070 Ti (16 GB, Driver 617.14) · ONNX Runtime 1.19.2 CUDA EP

## 1. 验收用例汇总

| 用例编号 | 状态 | 实测证据 |
|---|---|---|
| BASE-01 | 通过 | 独立初始化单仓库，只读核对原版参考资产及 SHA-256，确认 `manbo_e8_s168.pth` 文件头 `30 34 03 04`（v4 LoRA rank=32）；原版目录零改动，权重/WAV 均已被 `.gitignore` 隔离 |
| BASE-02 | 通过 | 离线隔离 venv 运行 PyTorch CPU FP32 基准，保存 `artifacts/m0/S1_fp32_cpu.wav`、`S2_fp32_cpu.wav` 与 `m0_baseline_report.json` |
| MODEL-01 | 通过 | 离线合并 v4 LoRA 至 `s2Gv4.pth`，冻结 6 项固定参考张量（`prompt_semantic`、`phones1`、`bert1`、`fea_ref`、`ge`、`mel2`）并导出中英文 G2P 词典与 `vocab.txt` |
| MODEL-02 | 通过 | 6 个逻辑阶段 ONNX 与 PyTorch FP32 逐阶段误差验证：`roberta` `1.5e-5`、`gpt_prefill` `1.8e-5`、`gpt_decode` `1.7e-5~2.7e-5`、`sovits_encp` `9.5e-7~1.6e-6`（3 组动态长度）、`cfm_step` `2.6e-6~2.9e-6`（3 组动态长度）、`hifigan` `9.2e-6`；全部有限值 |
| MODEL-03 | 待人工盲听 | 已生成对照 WAV：`artifacts/m0/S1_fp32_cpu.wav`、`artifacts/m1/S1_ort_fp32.wav`、`artifacts/m2/S1_go_cuda.wav`、`artifacts/m3/e2e_*.wav`，供用户亲自试听确认主观音色 |
| MODEL-04 | 通过 | 纯 Go（无 Python、无 CGO）通过官方 ORT C API v19 在 RTX 5070 Ti CUDA 加载全部 6 个 ONNX 模型（4.83s），输出 48 kHz 有效 PCM |
| IPC-01 | 通过 | C# `Grpc.Net.Client` ↔ Go `grpc-go` 经私有 Windows Named Pipe 完成 HTTP/2 gRPC 握手与 `ConfirmAudioStream`；无公开 TCP 端口；MockWorker 完整收发 48000 采样 + `TASK_END` |
| IPC-02 | 通过 | 真实跨进程中途调用 `StopAll(newEpoch)` + `CancelAllAsync(oldEpoch)`，旧任务返回 `SynthCancelled`，紧随其后的新任务（epoch=2）完整播出且无旧帧串播 |
| REAL-01 | 通过 | 启动 `out/MamboTTS.exe` 验证进程树为 `MamboTTS.exe → MamboCore.exe → MamboWorker.exe`，启动静默，无 Python / SAPI / 9880 依赖 |
| REAL-02 | 通过 | 真实 v4 CUDA 合成中文短句与混合句「今天用 UE5 做第 3 个测试。」，双命名管道回传至 C# `WasapiAudioPlayer` 渲染（自动化测试默认静音防打扰，输出样本已保存） |
| REAL-03 | 通过 | 播放中停止并立即发送新句无串播；关闭窗口及测试退出后核查残留 `MamboCore`/`MamboWorker` 进程数均为 **0** |
| REAL-04 | 通过 | 冷/热实测见下表（FP32 / 32 CFM 步）；未测游戏高负载与长时间驻留（归入 M4） |
| DATA-01 | 通过 | Git 仓库不含权重、模型包、WAV、数据库或私人语料 |

## 2. M3 端到端实测指标（RTX 5070 Ti · FP32 · 32 CFM Steps）

| 样本 | 模式 | 音频时长 | 合成首包 | 发送至起播 | 总合成耗时 | RTF | 证据文件 |
|---|---|---:|---:|---:|---:|---:|---|
| 预热加载 6 个模型 | CUDA EP | — | — | — | 4.83 s | — | `tests/MamboTTS.E2E` |
| `你好，这是一条曼波语音测试。` | 冷启动 | 2.88 s | 3078 ms | 3080 ms | 3078 ms | 1.07 | `artifacts/m3/e2e_cold_zh.wav` |
| `今天用 UE5 做第 3 个测试。` | 热启动 | 2.04 s | 1691 ms | 1692 ms | 1691 ms | 0.83 | `artifacts/m3/e2e_warm_mixed.wav` |
| `停止后的新消息播报正常。` | 停声后重发 | 2.04 s | 1779 ms | 1780 ms | 1779 ms | 0.87 | `artifacts/m3/e2e_after_stop.wav` |

## 3. 已知限制与后续（M4–M6）

- 当前使用 FP32 + 32 步 CFM 作为精度基线，热启动已达到实时（RTF 0.83）；M4 可进一步评估 FP16、16/8 步 CFM、CFM 条件缓存与 ORT I/O Binding 以压缩首包延迟与显存占用。
- 主观音色盲听（`MODEL-03`）及真实外放听感需你在本地试听确认。
- M5（三种游戏快速输入框对比）与 M6（完整队列/词典/历史/全局热键/托盘/设置）尚未展开。
