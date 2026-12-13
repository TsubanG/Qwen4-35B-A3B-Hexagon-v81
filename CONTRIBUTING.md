# Contributing to Qwen4-35B-A3B-Hexagon-v81

Contributions are welcome! All accepted contributions are licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).

## Repository Hygiene Rules

Before opening a pull request or pushing a commit, please verify that you **never** include:

1. **Qualcomm Proprietary SDK Files**: Do not commit Hexagon SDK headers (`HAP_*.h`, `remote*.h`, `dspqueue.h`, etc.), archives, or proprietary toolchain binaries. Reference `$HEXAGON_SDK_ROOT` in build scripts instead.
2. **Model Weights & Large Binaries**: Do not commit `.gguf`, `.q4hex`, `.bin`, `.safetensors`, `.apk`, `.so`, `.exe`, or toolchain archives.
3. **Keys & Secrets**: Do not commit Android keystores (`*.jks`, `*.keystore`), API tokens, `.env` files, or private signing configs.
4. **Device & Environment Artifacts**: Do not commit raw device dumps (`device_probe.txt`, `vkjson.txt`, etc.), ADB serial numbers, local LAN IP addresses, or hardcoded machine-specific user paths.

## Checking Before Commit

Run `git status -uall` and inspect `git diff --cached` before committing to verify no ignored or sensitive files are staged.
