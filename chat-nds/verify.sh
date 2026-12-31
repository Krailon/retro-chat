#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env.sh"
for tool in arm-none-eabi-gcc arm-none-eabi-g++ arm-none-eabi-objdump ndstool grit mmutil bin2c desmume-cli gdb-multiarch; do
    if [[ $(command -v "$tool") != "$NDS_TOOLS/"* ]]; then
        echo "Missing local $tool. Run ./setup.sh first." >&2
        exit 1
    fi
done

work=$(mktemp -d "$NDS_TOOLS/verify.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp -r "$BLOCKSDS/examples/console/arm7_console/." "$work"
cd "$work"
export NDS_HEADLESS=1 NDS_STATE_DIR=$work/state
CFLAGS='-g -Og' make
cat > check.gdb <<'GDB'
set confirm off
break main
continue
if $pc != (unsigned int)&main && $pc != ((unsigned int)&main & ~1)
    echo Unexpected stop address\n
    quit 1
end
info registers pc sp
x/4xw $pc
set $before = $pc
stepi
if $pc == $before
    echo Instruction did not advance\n
    quit 1
end
disconnect
GDB
for cpu in arm9 arm7; do
    echo "Checking $cpu"
    options=()
    if [[ $cpu == arm7 ]]; then options+=(--arm7); fi
    timeout -k 3 20 "$here/debug.sh" "${options[@]}" console_arm7_console.nds \
        "build/$cpu.elf" -batch -x check.gdb
done
echo 'DS build, ROM packaging and both GDB sessions passed.'
