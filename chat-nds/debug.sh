#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env.sh"
cpu=arm9
port=3333
if [[ ${1:-} == --arm7 ]]; then
    cpu=arm7
    port=3334
    shift
fi
if [[ $# -lt 2 || ! -f $1 || ! -f $2 ]]; then
    echo 'Usage: ./debug.sh [--arm7] ROM.nds symbols.elf [GDB options...]' >&2
    exit 2
fi
rom=$1
elf=$2
shift 2
"$here/run.sh" "$rom" "--${cpu}gdb" "$port" &
pid=$!
cleanup() {
    # SDL may defer termination indefinitely while the emulated CPU is paused.
    if kill "$pid" 2>/dev/null; then
        for ((i=0; i<10; i++)); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.05
        done
        kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT

# Check the listener without consuming the stub's single client connection.
address=$(printf '0100007F:%04X' "$port")
for ((i=0; i<100; i++)); do
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "DeSmuME exited before GDB could connect on port $port." >&2
        exit 1
    fi
    inode=$(awk -v addr="$address" '$2 == addr && $4 == "0A" {print $10}' /proc/net/tcp)
    if [[ -n $inode ]] && ls -l "/proc/$pid/fd" | grep -Fq "socket:[$inode]"; then
        gdb-multiarch -nx -q "$elf" -ex "target remote 127.0.0.1:$port" "$@"
        exit 0
    fi
    sleep 0.05
done
echo "Timed out waiting for the $cpu debugger on port $port." >&2
exit 1
