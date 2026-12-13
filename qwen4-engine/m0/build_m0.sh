#!/usr/bin/env bash
set -euo pipefail

SDK=/opt/hexagon-sdk
TOOLS=$SDK/tools/HEXAGON_Tools/21.0.04/Tools
HEX_CLANG=$TOOLS/bin/hexagon-clang
QAIC=$SDK/ipc/fastrpc/qaic/bin/qaic
QURT=$SDK/rtos/qurt/computev81
SRC="$(cd "$(dirname "$0")" && pwd)"
REF="${REF:-$SRC/../../ref-src}"
BUILD=/tmp/qwen4_m0_build
mkdir -p "$BUILD"

# 1. Generate FastRPC IDL header, stub (for ARM64 host), and skel (for Hexagon v81 DSP)
"$QAIC" -mdll -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs" -o "$BUILD" "$SRC/qwen4_m0.idl"

# Copy generated header & stub back to Windows build dir so NDK clang can build m0_host
mkdir -p "$SRC/build"
cp "$BUILD/qwen4_m0.h" "$BUILD/qwen4_m0_stub.c" "$SRC/build/"

# Also copy minimal SDK FastRPC headers needed by Android NDK host build
mkdir -p "$SRC/build/sdk_incs"
cp -r "$SDK/incs/"*.h "$SRC/build/sdk_incs/" 2>/dev/null || true
cp -r "$SDK/incs/stddef/"*.h "$SRC/build/sdk_incs/" 2>/dev/null || true
cp -r "$SDK/ipc/fastrpc/incs/"*.h "$SRC/build/sdk_incs/" 2>/dev/null || true

# 2. Compile Hexagon v81 DSP Skel (.so)
TARGET_NOOS="$TOOLS/target/hexagon/lib/v81"
CFLAGS="-mv81 -mcpu=v81 -mhvx=v81 -mhmx -O3 -G0 -fpic -fno-zero-initialized-in-bss -fdata-sections -Wall"
INCS="-I$BUILD -I$SDK/incs -I$SDK/incs/stddef -I$SDK/ipc/fastrpc/incs -I$QURT/include -I$QURT/include/qurt -I$QURT/include/posix"

"$HEX_CLANG" $CFLAGS $INCS -c "$SRC/m0_dsp.c" -o "$BUILD/m0_dsp.o"
"$HEX_CLANG" $CFLAGS $INCS -c "$BUILD/qwen4_m0_skel.c" -o "$BUILD/qwen4_m0_skel.o"

"$HEX_CLANG" -mv81 -mcpu=v81 -mhvx=v81 -mhmx -G0 -fpic \
    -Wl,-Bsymbolic \
    -Wl,-L"$TARGET_NOOS/G0/pic" \
    -Wl,-L"$TOOLS/target/hexagon/lib/" \
    -Wl,--no-threads \
    -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=free -Wl,--wrap=realloc -Wl,--wrap=memalign \
    -shared -Wl,-soname,libqwen4_m0_v81.so \
    -o "$BUILD/libqwen4_m0_v81.so" \
    "$BUILD/m0_dsp.o" "$BUILD/qwen4_m0_skel.o" -lc

# 3. Add SWIV ELF section (required by Snapdragon FastRPC loader on Android)
python3 "$REF/htp-swiv.py" -i "$BUILD/libqwen4_m0_v81.so" -o "$BUILD/libqwen4_m0_v81.so"

cp "$BUILD/libqwen4_m0_v81.so" "$SRC/build/libqwen4_m0_v81.so"
ls -lh "$SRC/build/libqwen4_m0_v81.so"
echo "DSP BUILD OK"
