#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ $# -lt 1 || ! -f $1 ]]; then
    echo 'Usage: ./run.sh ROM.nds [DeSmuME options...]' >&2
    exit 2
fi
rom=$(realpath "$1")
shift
export HOME=${NDS_STATE_DIR:-$NDS_TOOLS/state}
export XDG_CONFIG_HOME=$HOME/.config XDG_CACHE_HOME=$HOME/.cache XDG_DATA_HOME=$HOME/.local/share
mkdir -p "$HOME"
cd "$HOME"
if [[ -z ${DISPLAY:-}${WAYLAND_DISPLAY:-} || ${NDS_HEADLESS:-0} == 1 ]]; then
    export SDL_VIDEODRIVER=offscreen
    set -- --disable-sound "$@"
fi
exec desmume-cli "$@" "$rom"
