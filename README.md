# Qwen4-35B-A3B-Hexagon-v81

Bare-metal Qualcomm **Hexagon v81 NPU** inference engine and 100% offline Android chat app (`Qwen4Chat`) for running **Qwen4-35B-A3B** (40 layers: 30 Gated DeltaNet + 10 QSA sparse attention + 4-way Hyper-Connections + 256-choose-8 MoE + 20.5B UFS-streamed Engram) directly on unrooted **Snapdragon 8 Elite Gen 5 (`SM8850`)** phones.

> **项目简介（中文）**：面向未 Root 骁龙 8 Elite Gen 5（`SM8850` / Hexagon v81 NPU）手机的 100% 全无损裸机 DSP 推理引擎与纯原生全离线安卓客户端（`Qwen4Chat`，聊天流零 WebView、零 HTTP 代理、零 `INTERNET` 权限，另提供按需创建/销毁的无网络沙箱 HTML/SVG Artifact 预览），支持 App 内热切换 **Official / Heretic-v3 / Huihui** 三款模型并在停止时秒级释放约 8–10 GB 内存。

---

## Architecture & Milestones

- **M0 — Bare-Metal Hexagon v81 Loop (`qwen4-engine/m0`)**: Minimal FastRPC host + Hexagon v81 DSP skel independent of `llama.cpp`, verifying 8 MB VTCM on-chip allocation, DMA64 async transfers, HVX/HMX throughput, PMU cycle counters, and 40-bit extended VA multi-slab mapping.
- **M1 — Zero-Dependency Pure C Reference (`qwen4-engine/m1`)**: Pure C reference implementation of the full Qwen4-35B-A3B computation graph for layer-by-layer numerical verification.
- **M2 — Custom `.q4hex` Packed Format & Whole-Graph Hexagon v81 Engine (`qwen4-engine/m2`)**:
  - Custom packed weight format tailored for Hexagon v81 HVX/HMX and 8 MB VTCM, supporting 40-bit extended DSP VA across 256 MB slabs so all 40 layers fit in DSP memory with zero CPU layer fallback.
  - Parallel host-side UFS 4.1 async prefetch for the 20.5B Engram table (`per_layer_tok_embd`), hiding flash latency behind DSP compute with zero permanent RAM footprint for Engram weights.
- **M3 — 100% Lossless Kernel Tuning & Pure-Native `Qwen4Chat` Android App (`qwen4-app`)**:
  - Strictly lossless DSP micro-kernels (`NUM_THREADS=8`, zero-spill SW-pipelined `vlut16` batch dequantizers, persistent single-`pool_run` MoE & HC workers, pure-FP32 zero-spill GDN recurrence state (`192 MiB`) with range-reduced degree-7 minimax HVX `softplus` `<1.11e-6` max error, fused QSA heads, full 248,320-vocab HMX `LM_Head` with min-heap Top-256 logit return before penalties, plus native `F16_T` support for sensitive matrices) + DFlash-2 speculative verification.
  - Multi-model `.q4hex` packer (`qwen4_pack.c`, `qwen4_pack_quants.h`, `iq_tables_extra.h`): supports `Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ2_S`, layer-aware `Q2_K`/`IQ2_XXS`/`Q1_0` MoE packing, optional `--f16-sensitive`, and `"none"` LoRA mode (`Official` / `Heretic-v3` / `Huihui`).
  - Exact Qwen4 Unicode BPE pre-tokenizer state machine (`qwen4_bpe.h`): prevents CJK/Japanese mid-word chopping and preserves 20.5B Engram n-gram lookups on long non-English prompts.
  - Pure-native Android chat feed (`com.qwen4.local`) running the engine in an isolated `:engine` process via **Direct JNI + Binder IPC** (`ZERO HTTP server`, `ZERO INTERNET permission`, `<uses-native-library android:name="libcdsprpc.so"/>`), Android `ACTION_SEND` (`text/plain`) share-to-composer support, in-App zero-crash multi-model hot-switcher, 5-level thinking budget (`0/256/512/1536/-1`) with 48-token graceful sentence/newline + unclosed-fence closing window, upgraded CPU-side sampler (`Top-256` pre-penalty scope, `Min-P=0.05`, `DRY=0.80` sequence-level repetition penalty aligned across target & DFlash-2 draft, `Presence`/`Frequency`/`Repeat` penalties, monotonic-clock/deterministic `--seed`), non-blocking live repetition-loop warning, incremental Markdown/code highlighting with live-scrollable tables, and an on-demand offline HTML/SVG Artifact sandbox (`WebView` created only on preview tap and destroyed on close).
  - Reproducible CLI & evaluation harness flags (`--out-file`, `--json-summary`, `--prompt-file`, `--seed`, `--min-p`, `--dry-multiplier`, `--frequency-penalty`) for automated multi-task regression testing.

---

## Verified Hardware Measurements (Xiaomi 17, `SM8850`)

All figures below were **measured directly on an unrooted Xiaomi 17** (`SM8850`, 16 GB LPDDR5X-5333, 512 GB UFS 4.1):

- **M0 Bare-Metal Hexagon v81 Microbenchmark**:
  - **DMA64 Bandwidth**: **70.12 GB/s** (2–4 threads, 256 KB chunks, DSP ~2112 MHz)
  - **HMX FP16 Compute**: **24.74 TFLOPS** (`err=0x0`)
  - **40-bit Extended VA Capacity**: **9.00 GB** mapped cleanly across **36 × 256 MB slabs**
- **3-Model Head-to-Head Verification (Pure FP32 GDN + Fixed BPE Pre-Tokenizer + DFlash-2, `--verify-batch mismatches=0` on all 3)**:

| Model | DSP RAM (Slabs) | Quicksort (`ndraft=4`) | Pure `B=1` (`--no-df2`) | Riddle (`budget=512`, `Pres=0.6`) | Snail Math (`budget=512`) | Python LRU (`budget=256`) | Long JP → CN (`budget=512`, `Pres=0.6`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Heretic-v3** (`Compact` + LoRA) | `7.89 GiB` (`35`) | **38.80 tok/s** (`PF 92.93`, `acc=3.52`) | **21.44 tok/s** | **21.15 tok/s** (`55` think, `0x0`, `人`) | **20.46 tok/s** (`408` think, `0x0`, **`第 8 天`**) | **20.70 tok/s** (`256` think, `0x9`) | **16.75 tok/s** (`PF 106.26`, `372` think, `0x0`, OK) |
| **Official** (`Compact`, no LoRA) | `7.89 GiB` (`35`) | **28.89 tok/s** (`PF 88.55`, `acc=3.06`) | — | **20.45 tok/s** (`259` think, `0x0`, `人`) | **19.46 tok/s** (`--no-df2`, `512` think, `0x9`, `11 days`) | **20.57 tok/s** (`172` think, `0x8`) | **17.53 tok/s** (`PF 103.18`, `267` think, `0x0`, OK) |
| **Huihui** (`UD-IQ2_XXS` layer-aware) | `8.31 GiB` (`38`) | **32.34 tok/s** (`PF 80.75`, `acc=3.39`) | **19.66 tok/s** | **19.35 tok/s** (`131` think, `0x0`, `人`) | **20.13 tok/s** (`317` think, `0x6` loop stopped) | **23.68 tok/s** (`256` think, `0x9`, clean code) | **14.39 tok/s** (`PF 78.35`, `333` think, `0x0`, OK) |

- **`Qwen4Chat` App Resource & Switching Lifecycle**:
  - In-App hot-switch (`Official` READY `8.75s` -> `Heretic-v3` READY `6.10s`) and `Huihui` (`38` slabs, READY `10.02s`) verified with **0 crashes** (`logcat -b crash` empty).
  - Stop Engine reclaims memory cleanly to **`10.02–10.60 GB` `MemAvailable`** (`0` residual `:engine` processes).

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
