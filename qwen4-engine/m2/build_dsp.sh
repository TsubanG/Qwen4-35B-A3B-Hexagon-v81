#!/usr/bin/env bash
set -euo pipefail

SDK=/opt/hexagon-sdk
TOOLS=$SDK/tools/HEXAGON_Tools/21.0.04/Tools
HEX_CLANG=$TOOLS/bin/hexagon-clang
QAIC=$SDK/ipc/fastrpc/qaic/bin/qaic
QURT=$SDK/rtos/qurt/computev81
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REF="$(cd "$SRC/../../ref-src" && pwd)"
BUILD=/tmp/qwen4_m2_build
mkdir -p "$BUILD" "$SRC/build"

"$QAIC" -mdll -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs" -o "$BUILD" "$SRC/qwen4_dsp.idl"
cp "$BUILD/qwen4_dsp.h" "$BUILD/qwen4_dsp_stub.c" "$SRC/build/"

TARGET_NOOS="$TOOLS/target/hexagon/lib/v81"
CFLAGS="-mv81 -mcpu=v81 -mhvx=v81 -mhvx-length=128B -mhmx -O3 -G0 -fpic -fno-zero-initialized-in-bss -fdata-sections -Wall"
INCS="-I$BUILD -I$SRC -I$SDK/incs -I$SDK/incs/stddef -I$SDK/ipc/fastrpc/incs -I$QURT/include -I$QURT/include/qurt -I$QURT/include/posix"

"$HEX_CLANG" $CFLAGS $INCS -c "$SRC/qwen4_dsp.c" -o "$BUILD/qwen4_dsp.o"
"$HEX_CLANG" $CFLAGS $INCS -c "$BUILD/qwen4_dsp_skel.c" -o "$BUILD/qwen4_dsp_skel.o"

"$HEX_CLANG" -mv81 -mcpu=v81 -mhvx=v81 -mhmx -G0 -fpic \
    -Wl,-Bsymbolic \
    -Wl,-L"$TARGET_NOOS/G0/pic" \
    -Wl,-L"$TOOLS/target/hexagon/lib/" \
    -Wl,--no-threads \
    -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=free -Wl,--wrap=realloc -Wl,--wrap=memalign \
    -shared -Wl,-soname,libqwen4_dsp_v81.so \
    -o "$BUILD/libqwen4_dsp_v81.so" \
    "$BUILD/qwen4_dsp.o" "$BUILD/qwen4_dsp_skel.o" -lc -lm

python3 "$REF/htp-swiv.py" -i "$BUILD/libqwen4_dsp_v81.so" -o "$BUILD/libqwen4_dsp_v81.so"

cp "$BUILD/libqwen4_dsp_v81.so" "$SRC/build/libqwen4_dsp_v81.so"
ls -lh "$SRC/build/libqwen4_dsp_v81.so"
echo "M2 DSP BUILD OK"
