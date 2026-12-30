# CPU 推理性能基准报告

[文档首页](README.md) · [M4 GPU 基准](M4-BENCHMARK.md) · [系统架构](ARCHITECTURE.md)

## 1. 测试环境

- **CPU**：Intel Core i9-14900K（24 核 32 线程，8P + 16E）
- **模型包**：`manbo-v4-split-p1`（Phase 1 拆分版，含 FP16 去重 `gpt_weights.bin` + 6 个 ONNX 模型）
- **推理引擎**：纯 Go + ONNX Runtime 1.19.2 `CPUExecutionProvider`（`GraphOptEnableAll` + `InterOpNumThreads=1`）
- **测试命令**：`go test -v -timeout 15m -run TestCpuInferenceBenchmark ./internal/inference`

---

## 2. CPU 线程数扫描（CFM 8 步，短句 `"哈喽，这里是曼波实时语音测试。"`，音频 2.92s）

| CPU 线程数 | 模型加载耗时 | 冷态合成耗时 / RTF | 热态合成耗时 / RTF | 结论 |
| :---: | :---: | :---: | :---: | :--- |
| 4 线程 | 9.68s | 18.69s / `6.40` | 18.65s / `6.39` | 算力未打满 |
| 8 线程 | 8.45s | 12.37s / `4.23` | 12.37s / `4.24` | 吃满 P 核 |
| **12 线程** | **8.36s** | **11.06s / `3.79`** | **11.16s / `3.82`** | **最优甜点（自动模式上限已设为 12）** |
| 16 线程 | 8.41s | 13.48s / `4.62` | 13.85s / `4.74` | 跨 P/E 核与内存带宽争抢，慢 24% |

---

## 3. CFM 采样步数扫描（12 线程 CPU vs RTX 5070 Ti GPU）

测试句：
- `short_zh`：`"哈喽，这里是曼波实时语音测试。"`（生成 2.92s / 140,160 samples @ 48 kHz）
- `mixed_zh_en`：`"欢迎来到 MamboTTS Live，现在正在进行 CPU 性能测试。"`（生成 4.32s / 207,360 samples @ 48 kHz）

| 设备 & 步长 | `short_zh` 耗时 / RTF | `mixed_zh_en` 耗时 / RTF |
| :--- | :---: | :---: |
| **CPU (12 线程) · 8 步（CPU 推荐）** | **11.03s / `3.78`** | **15.66s / `3.63`** |
| **CPU (12 线程) · 16 步** | 19.56s / `6.70` | 27.42s / `6.35` |
| **CPU (12 线程) · 32 步** | 35.95s / `12.31` | 50.20s / `11.62` |
| *参考：RTX 5070 Ti CUDA · 8 步* | *0.94s / `0.45`* | — |
| *参考：RTX 5070 Ti CUDA · 16 步（GPU 默认）* | *1.3s / `0.59`* | — |
| *参考：RTX 5070 Ti CUDA · 32 步* | *1.6s / `0.78`* | — |

---

## 4. 工程结论与默认策略

1. **完整兼容无 NVIDIA 显卡设备**：首次环境配置第 2 步支持选择「**仅 CPU 运行库（~12 MB）**」，仅拉取 `onnxruntime 1.19.2` 无需 1.6 GB CUDA DLL，且自动切换默认 `ExecutionDevice = Cpu` 与 `SampleSteps = 8`。
2. **默认自动线程调优**：实测显示超过 12 线程会因内存带宽瓶颈与异构核调度导致性能回退，因此 `CPUThreads = 0`（自动）默认按 `clamp(NumCPU/2, 1, 12)` 分配线程，用户亦可在「设置 → 音频」手动指定 `4 / 8 / 12 / 16`。
3. **适用场景建议**：
   - **纯 CPU**：RTF 约 `3.6 – 3.8`（8 步），适合无 N 卡电脑兜底体验或非实时语音播报；
   - **NVIDIA GPU (CUDA)**：RTF `0.45 – 0.59`，为游戏连麦与低延迟实时播报的首选。
