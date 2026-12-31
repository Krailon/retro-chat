#!/usr/bin/env bash
# Source this file to use the project-local Nintendo DS tools in Bash.
export NDS_TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.tools"
export WONDERFUL_TOOLCHAIN="$NDS_TOOLS/wonderful"
export BLOCKSDS="$WONDERFUL_TOOLCHAIN/thirdparty/blocksds/core"
export BLOCKSDSEXT="$WONDERFUL_TOOLCHAIN/thirdparty/blocksds/external"
export ARM_NONE_EABI_PATH="$WONDERFUL_TOOLCHAIN/toolchain/gcc-arm-none-eabi/bin/"
export PATH="$NDS_TOOLS/bin:$ARM_NONE_EABI_PATH:$BLOCKSDS/tools/ndstool:$BLOCKSDS/tools/grit:$BLOCKSDS/tools/mmutil:$BLOCKSDS/tools/bin2c:$PATH"
