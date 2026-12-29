# ChatNDS development tools

Run these commands from `chat-nds` in Bash on x86-64 Ubuntu 26.04.

```bash
./setup.sh
./verify.sh
source env.sh
```

Setup downloads the versions and SHA-256 checksums pinned in `tools.lock`,
extracts them under `.tools/`, and builds the DeSmuME CLI with GDB enabled.
It needs a checkout path without spaces, a native C/C++ build environment
(GCC, Make, pkg-config, zlib development files), Python 3, curl, tar, xz,
dpkg-deb and the standard Ubuntu desktop runtime libraries including Mesa.
Use `JOBS=4 ./setup.sh` to limit parallel compilation. No sudo or shell
profile changes are needed. Rerun setup after moving the checkout because
the SDK executables use absolute paths to their local musl loader.

Verification builds the BlocksDS dual-CPU console example in a temporary
directory. It starts the emulator twice, breaks at each CPU's `main`, reads
registers and memory, and checks that one instruction advances the program
counter. This requires local TCP sockets and access to Linux `/proc`.
The temporary ROM and emulator state are removed on exit.

## Building and debugging

`source env.sh` sets the BlocksDS paths and adds the local tools to this shell.
The [BlocksDS SDK](https://blocksds.skylyrac.net/docs/) includes libnds, ARM
GCC/G++, binutils, asset tools, ndstool, templates and examples under
`$BLOCKSDS`. Use Make in a BlocksDS project. For source-level debugging,
build from clean objects with `CFLAGS='-g -Og' CXXFLAGS='-g -Og' make`.

The launchers load the environment automatically. Supply a ROM and the
matching unstripped ELF from the same build.

```bash
./run.sh game.nds
./debug.sh game.nds build/arm9.elf
./debug.sh --arm7 game.nds build/arm7.elf
```

[DeSmuME](https://github.com/TASEmulators/desmume) opens a window when a
display is available. Headless shells use SDL offscreen rendering with audio
disabled. Force this with `NDS_HEADLESS=1`. To use a virtual X display instead,
run `source env.sh` then `xvfb-run -a ./run.sh game.nds` with xauth installed.
Emulator settings are stored in `.tools/state/`.

The debugger starts paused on localhost port 3333 for ARM9 or 3334 for ARM7.
Use `break main`, `continue`, `info registers`, `x/4xw $sp`, `stepi` and `quit`.
Exiting GDB stops the emulator. Additional GDB arguments are passed through,
so batch commands work too.

```bash
./debug.sh game.nds build/arm9.elf -batch -ex 'break main' -ex continue -ex 'info registers' -ex disconnect
```

GDB may report a missing SDK startup assembly file before reaching application
code. Run from the build's original working directory for relative source paths.
See the [BlocksDS debugging guide](https://blocksds.skylyrac.net/docs/guides/debugging/)
for more on selecting CPU symbols.
