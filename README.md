# Qwen4-35B-A3B-Hexagon-v81

Bare-metal Qualcomm **Hexagon v81 NPU** inference engine and 100% offline pure-native Android chat app (`Qwen4Chat`) for running **Qwen4-35B-A3B** (40 layers: 30 Gated DeltaNet + 10 QSA sparse attention + 4-way Hyper-Connections + 256-choose-8 MoE + 20.5B UFS-streamed Engram) directly on unrooted **Snapdragon 8 Elite Gen 5 (`SM8850`)** phones.

> **项目简介（中文）**：面向未 Root 骁龙 8 Elite Gen 5（`SM8850` / Hexagon v81 NPU）手机的 100% 全无损裸机 DSP 推理引擎与纯原生全离线安卓客户端（`Qwen4Chat`，零 WebView / 零 HTTP 代理 / 无网络权限），通过 40-bit 多 Slab 映射与 UFS 4.1 零内存占用异步预取，在 16 GB 手机上实现 Qwen4-35B-A3B 的整图全 NPU 推理。

---

## Architecture & Milestones

- **M0 — Bare-Metal Hexagon v81 Loop (`qwen4-engine/m0`)**: Minimal FastRPC host + Hexagon v81 DSP skel independent of `llama.cpp`, verifying 8 MB VTCM on-chip allocation, DMA64 async transfers, HVX/HMX throughput, PMU cycle counters, and 40-bit extended VA multi-slab mapping.
- **M1 — Zero-Dependency Pure C Reference (`qwen4-engine/m1`)**: Pure C reference implementation of the full Qwen4-35B-A3B computation graph for layer-by-layer numerical verification.
- **M2 — Custom `.q4hex` Packed Format & Whole-Graph Hexagon v81 Engine (`qwen4-engine/m2`)**:
  - Custom packed weight format tailored for Hexagon v81 HVX/HMX and 8 MB VTCM, supporting 40-bit extended DSP VA across 256 MB slabs so all 40 layers fit in DSP memory with zero CPU layer fallback.
  - Parallel host-side UFS 4.1 async prefetch for the 20.5B Engram table (`per_layer_tok_embd`), hiding flash latency behind DSP compute with zero permanent RAM footprint for Engram weights.
- **M3 — 100% Lossless Kernel Tuning & Pure-Native `Qwen4Chat` Android App (`qwen4-app`)**:
  - Strictly lossless DSP micro-kernels (`NUM_THREADS=8`, zero-spill SW-pipelined `vlut16` batch dequantizers, persistent single-`pool_run` MoE & HC workers, zero-spill GDN recurrence, fused QSA heads, draft-only self-adaptive LM_Head vocab slice with full 248,320-vocab target verification) + DFlash-2 speculative verification.
  - Pure-native Android UI (`com.qwen4.local`) running the engine in an isolated `:engine` process via **Direct JNI + Binder IPC** (`WebViews: 0`, zero HTTP server, zero `INTERNET` permission, `<uses-native-library android:name="libcdsprpc.so"/>`), 5-level thinking budget (`0/256/512/1536/-1`) with official Qwen4 sampling recipes & anti-loop guard, incremental Markdown/code highlighting, and instant RAM reclamation when stopped.

---

## Verified Hardware Measurements (Xiaomi 17, `SM8850`)

All figures below were **measured directly on an unrooted Xiaomi 17** (`SM8850`, 16 GB LPDDR5X-5333, 512 GB UFS 4.1, Android 17 / SDK 37, SELinux Enforcing):

- **M0 Bare-Metal Hexagon v81 Microbenchmark**:
  - **DMA64 Bandwidth**: **70.12 GB/s** (2–4 threads, 256 KB chunks, DSP ~2112 MHz)
  - **HMX FP16 Compute**: **24.74 TFLOPS** (`err=0x0`)
  - **40-bit Extended VA Capacity**: **9.00 GB** mapped cleanly across **36 × 256 MB slabs**
- **M2/M3 Whole-Graph 100% Lossless Verified Performance** (full Top-8 MoE, untouched FP16 HMX target weights, full 248,320 target LM_Head, `--verify-batch mismatches=0`):
  - **Model Load Time**: **~4.3–5.4 s** CLI / **~7.1 s** App to map all **40 layers** (**35 slabs**, **7.89 GiB**) + DFlash-2 (`136.15 MiB`) directly into Hexagon v81 40-bit VA with **zero CPU fallback**
  - **20.5B Engram UFS Overlap**: Measured `PLE_wait = 0.002 ms/step` (flash lookup hidden behind DSP compute)
  - **Code Python LRU (`ndraft=4`, 256 tok, DFlash-2 + Engram)**: **33.49 tok/s** (**4.01×** vs `8.35 tok/s` `llama.cpp` baseline; `draft=5.93 ms`, `verify=73.43 ms`, `avg_acc=2.89`)
  - **Code Python LRU (`ndraft=5`, 256 tok)**: **32.79 tok/s** (`avg_acc=3.04`)
  - **Pure HMX `B=1` (`--no-df2`, no speculation)**: **22.62 tok/s** cool / **22.27–22.32 tok/s** warm (**2.71×** baseline)
  - **Chinese Prose (128 tok)**: **22.01–22.15 tok/s** Pure `B=1` / **16.67–18.62 tok/s** `ndraft=4`
  - **English Prose / Abliterated (128 tok, `ndraft=4`)**: **20.32 tok/s** English / **20.82 tok/s** Abliterated (zero-refusal)
  - **Long Prefill (`B=24`, 294 tok with 20.5B UFS Engram)**: **128.84 tok/s**
  - **Pure-Native `Qwen4Chat` App**: `WebViews: 0`, `~58 MB` idle UI PSS, Stop Engine instant `+8.72 GB` RAM reclaim (`2.02 GB -> 10.74 GB`, `0` residual processes)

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

1. **Build the Hexagon v81 DSP skel** (Linux / WSL with Qualcomm Hexagon SDK & `qaic` configured):
   ```bash
   bash qwen4-engine/m2/build_dsp.sh
   ```
   This generates FastRPC stubs (`qwen4-engine/m2/build/qwen4_dsp_stub.c`, `qwen4_dsp.h`) and links `qwen4-engine/m2/build/libqwen4_dsp_v81.so`.

2. **Build and install the pure-native `Qwen4Chat.apk`** (Windows PowerShell with Android SDK Build-Tools 35, NDK r30, and JDK 17+):
   ```powershell
   # Build APK only
   .\build_and_install.ps1 -BuildOnly

   # Build and install to connected ADB device (supports optional -Device and -AdbPort)
   .\build_and_install.ps1
   ```

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
