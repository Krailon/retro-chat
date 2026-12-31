#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
backend=${1:-cpu}
case "$backend" in
    cpu|cuda) ;;
    *) echo 'Usage: ./setup.sh [cpu|cuda]' >&2; exit 2 ;;
esac
export UV_CACHE_DIR=$PWD/.uv/cache UV_PYTHON_INSTALL_DIR=$PWD/.uv/python
export UV_NATIVE_TLS=true UV_HTTP_TIMEOUT=180
if [[ ! -x .uv/uv ]]; then
    mkdir -p .uv
    url=https://files.pythonhosted.org/packages/31/91/1042d0966a30e937df500daed63e1f61018714406ce4023c8a6e6d2dcf7c/uv-0.9.18-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
    curl -fsSL --retry 3 "$url" -o .uv/uv.whl
    echo '3332188fd8d96a68e5001409a52156dced910bf1bc41ec3066534cffcd46eb68  .uv/uv.whl' | sha256sum -c -
    unzip -p .uv/uv.whl '*/scripts/uv' > .uv/uv
    chmod +x .uv/uv
fi
.uv/uv sync --locked --extra "$backend"
