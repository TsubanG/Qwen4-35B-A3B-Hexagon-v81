# Qwen4-35B-A3B-Hexagon-v81

Bare-metal Qualcomm **Hexagon v81 NPU** inference engine and 100% offline Android WebUI launcher (`Qwen4Chat`) for running **Qwen4-35B-A3B** (40 layers: 30 Gated DeltaNet + 10 QSA sparse attention + 4-way Hyper-Connections + 256-choose-8 MoE + 20.5B UFS-streamed Engram) directly on unrooted **Snapdragon 8 Elite Gen 5 (`SM8850`)** phones.

> **项目简介（中文）**：面向未 Root 骁龙 8 Elite Gen 5（`SM8850` / Hexagon v81 NPU）手机的裸机 DSP 推理引擎与全离线安卓 WebUI 客户端（`Qwen4Chat`），通过 40-bit 多 Slab 映射与 UFS 4.1 零内存占用异步预取，在 16 GB 手机上实现 Qwen4-35B-A3B 的整图全 NPU 推理。

---

## Architecture & Milestones

- **M0 — Bare-Metal Hexagon v81 Loop (`qwen4-engine/m0`)**: Minimal FastRPC host + Hexagon v81 DSP skel independent of `llama.cpp`, verifying 8 MB VTCM on-chip allocation, DMA64 async transfers, HVX/HMX throughput, PMU cycle counters, and 40-bit extended VA multi-slab mapping.
- **M1 — Zero-Dependency Pure C Reference (`qwen4-engine/m1`)**: Pure C reference implementation of the full Qwen4-35B-A3B computation graph for layer-by-layer numerical verification.
- **M2 — Custom `.q4hex` Packed Format & Whole-Graph Hexagon v81 Engine (`qwen4-engine/m2`)**:
  - Custom packed weight format tailored for Hexagon v81 HVX/HMX and 8 MB VTCM, supporting 40-bit extended DSP VA across 256 MB slabs so all 40 layers fit in DSP memory with zero CPU layer fallback.
  - Parallel host-side UFS 4.1 async prefetch for the 20.5B Engram table (`per_layer_tok_embd`), hiding flash latency behind DSP compute with zero permanent RAM footprint for Engram weights.
- **M3 — Kernel Tuning & `Qwen4Chat` Offline Android App (`qwen4-app`)**: Pure offline WebUI chat launcher (`com.qwen4.local`) running the engine in-process with `<uses-native-library android:name="libcdsprpc.so"/>`, designed to load on demand in Airplane Mode and immediately release RAM when stopped. *(Optimization and APK integration are currently in progress.)*

---

## Verified Hardware Measurements (Xiaomi 17, `SM8850`)

All figures below were **measured directly on an unrooted Xiaomi 17** (`SM8850`, 16 GB LPDDR5X-5333, 512 GB UFS 4.1, Android 17 / SDK 37, SELinux Enforcing):

- **M0 Bare-Metal Hexagon v81 Microbenchmark**:
  - **DMA64 Bandwidth**: **70.12 GB/s** (2–4 threads, 256 KB chunks, DSP ~2112 MHz)
  - **HMX FP16 Compute**: **24.74 TFLOPS** (`err=0x0`)
  - **40-bit Extended VA Capacity**: **9.00 GB** mapped cleanly across **36 × 256 MB slabs**
- **M2 Whole-Graph Bring-up**:
  - **Model Load Time**: **~4.6–5.6 s** to map all **40 layers** (**35 slabs**, **7.96 GiB**) directly into Hexagon v81 40-bit VA with **zero CPU fallback**
  - **20.5B Engram UFS Overlap**: Measured `PLE_wait = 0.001 ms/tok` (flash lookup hidden behind DSP compute)
  - **Numerical Correctness**: Coherent end-to-end 40-layer forward generation verified on device (`"The capital of France is"` -> `" Paris. The capital of the United States is Washington, D"`)
  - **Current Status**: Multi-thread HVX/HMX kernel vectorization, throughput optimization, and pure WebUI `Qwen4Chat.apk` integration are actively in progress (final optimized tok/s benchmarks will be published once measured on device).

---

## Prerequisites

- **Android SDK** (Platform 35 + Build-Tools 35.0.0) & **Android NDK** (tested with NDK r30 / `aarch64-linux-android29-clang`)
- **JDK 17**
- **Qualcomm Hexagon SDK** (set `$HEXAGON_SDK_ROOT`)
  - > **Notice**: Qualcomm proprietary Hexagon SDK headers, libraries, and tools (`HAP_*.h`, QAIC IDL compiler, `hexagon-clang`, etc.) are **NOT** included in this repository. You must obtain and install the Hexagon SDK directly from Qualcomm under Qualcomm's license terms.

---

## Model Weights Notice

This repository contains **source code and tooling only** — **no model weights, LoRAs, or quantized checkpoints are distributed here**.

On the target Android device, place your own Qwen4 weight files under standard user-accessible storage:

```text
/sdcard/Models/Qwen4/
```

---

## Building

*(Build scripts and engine sources under `qwen4-engine/` and `qwen4-app/` will be documented alongside the M3 release once multi-thread HVX/HMX optimization and APK packaging stabilize.)*

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
