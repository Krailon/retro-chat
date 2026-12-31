#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD/.tools
if [[ $(uname -sm) != "Linux x86_64" || $PWD == *[[:space:]]* ]]; then
    echo "Use x86-64 Linux and a checkout path without spaces." >&2
    exit 1
fi
host=$root/host/usr
wf=$root/wonderful
stamp=$(sha256sum tools.lock setup.sh)
if [[ -f "$root/ready" && $(cat "$root/ready") == "$root $stamp" &&
      -x "$host/bin/desmume-cli" && -x "$wf/toolchain/gcc-arm-none-eabi/bin/arm-none-eabi-gcc" ]]; then
    echo 'DS tools already installed. Run ./verify.sh to test them.'
    exit 0
fi
mkdir -p "$root"/{cache,bin,state} "$wf/etc"

fetch() {
    local hash=$1 url=$2 file=".tools/cache/${2##*/}"
    if [[ ! -f "$file" ]]; then
        echo "Fetching ${url##*/}"
        curl -fsSL --retry 3 --connect-timeout 15 "$url" -o "$file.part" || return 1
        echo "$hash  $file.part" | sha256sum -c --quiet - || return 1
        mv "$file.part" "$file"
    else
        echo "$hash  $file" | sha256sum -c --quiet -
    fi
}
export -f fetch
xargs -P 6 -n 2 bash -c 'fetch "$@"' _ < tools.lock

work=$(mktemp -d "$root/build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
while read -r hash url; do
    package="$root/cache/${url##*/}"
    case "$url" in
        *.deb) dpkg-deb -x "$package" "$root/host" ;;
        *.pkg.tar.xz) tar -xJf "$package" -C "$wf" --exclude='.PKGINFO' --exclude='.BUILDINFO' --exclude='.MTREE' ;;
        https://codeload.github.com/*) tar -xzf "$package" --strip-components=1 -C "$work" ;;
    esac
done < tools.lock

# musl reads its library search path relative to the interpreter.
echo "$wf/lib" > "$wf/etc/ld-musl-x86_64.path"
patch=$host/bin/patchelf
# Relocate Wonderful host executables only. Leave ARM targets untouched.
while IFS= read -r -d '' file; do
    if [[ $("$patch" --print-interpreter "$file" 2>/dev/null) == /opt/wonderful/* ]]; then
        "$patch" --set-interpreter "$wf/lib/ld-musl-x86_64.so.1" "$file"
    fi
done < <(find "$wf" -type f -perm /111 -print0)

# Keep host library overrides out of the interactive shell and the ARM tools.
cat > "$root/bin/launcher" <<'LAUNCH'
#!/usr/bin/env bash
host=$(cd "$(dirname "$0")/../host/usr" && pwd)
lib=$host/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH=$lib:$lib/pulseaudio${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$host/bin:$PATH
case ${0##*/} in
    gdb-multiarch) exec "$host/bin/gdb-multiarch" --data-directory="$host/share/gdb" "$@" ;;
    *) exec "$host/bin/${0##*/}" "$@" ;;
esac
LAUNCH
chmod +x "$root/bin/launcher"
for name in desmume-cli gdb-multiarch xvfb-run; do
    ln -sf launcher "$root/bin/$name"
done

lib=$host/lib/x86_64-linux-gnu
export PATH=$host/bin:$PATH PYTHONPATH=$host/lib/python3/dist-packages
export CPATH=$host/include/x86_64-linux-gnu
export LD_LIBRARY_PATH=$lib:$lib/pulseaudio
export PKG_CONFIG_LIBDIR=$lib/pkgconfig:$host/share/pkgconfig
# Only the shared libraries are used. Avoid pulling unrelated static dependencies.
sed -i -e 's|^prefix=.*|prefix='"$host"'|' -e '/^Requires.private:/d' "$lib"/pkgconfig/*.pc "$host"/share/pkgconfig/*.pc
cp "$lib/pkgconfig/libpcap.pc" "$lib/pkgconfig/pcap.pc"
cp /usr/lib/x86_64-linux-gnu/pkgconfig/zlib.pc "$lib/pkgconfig/"
src=$work/desmume/src
sed -i 's/htonl (INADDR_ANY)/htonl (INADDR_LOOPBACK)/' "$src/gdbstub/gdbstub.cpp"
grep -q 'htonl (INADDR_LOOPBACK)' "$src/gdbstub/gdbstub.cpp"
echo "Building DeSmuME CLI with local GDB support (see .tools/build.log)"
if ! (meson setup "$work/out" "$src/frontend/posix" -Dfrontend-gtk=false \
         -Dfrontend-cli=true -Dgdb-stub=true --buildtype=release -Doptimization=2 &&
      ninja -C "$work/out" -j "${JOBS:-8}") > "$root/build.log" 2>&1; then
    tail -n 40 "$root/build.log" >&2
    exit 1
fi
install -m 755 "$work/out/cli/desmume-cli" "$host/bin/"
echo "$root $stamp" > "$root/ready"
echo "Installed DS tools. Run ./verify.sh to test them."
