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

## Build and run ChatNDS

The build reads the matching `model.bin`, `layout.json` and `tokenizer.json`
from `training/runs/export/`. This directory is local and ignored by Git.
If starting from a checkpoint, follow [quantization and export](#quantization-and-export)
first. The current ROM uses the QAT checkpoint exported with `--group 32`.

```bash
source env.sh
make -j4
./run.sh chat-nds.nds
```

The resulting `chat-nds.nds` contains everything needed to generate text
offline. Only the ROM needs to be copied to a DS homebrew launcher.

| Control | Action |
|---|---|
| Touchscreen | Type or backspace in the opening, up to 255 printable ASCII characters |
| A or Enter | Continue the opening, or retry it with a new draw |
| X | Try “Once upon a time” |
| B | Stop generation and keep the partial story on screen |
| Select | Clear the opening and story, including during generation |

The top screen shows prompt progress and then streams up to 64 new tokens.
Generation stops at the end-of-story token or 256 total tokens. Typing again
edits the original opening. The console maps common curly quotes to ASCII
and shows unsupported bytes as `?`.

The ARM9 reads signed INT4 weights directly from the embedded image.
`assets.py` validates the tensor layout and builds compact BPE and math tables
with standard Python. Each layer caches INT8 keys and values with per-head
scales. The output projection runs only when a prediction is needed. The
integer sampler uses top-k 20, temperature 0.8 and a seed of 42 at boot.
Its random number generator differs from PyTorch's, so stories can differ.

### Runtime checks

Both checks use the [training environment](#training-on-the-host). Run from
`chat-nds` after sourcing `env.sh`.

```bash
make test
make test-nds
arm-none-eabi-size build/chat-nds.elf
```

`make test` builds the portable C runtime on the host. It compares tokenization
and all 2,048 fixed-point logits against the exported fixture and the Python
reference, including a 256-token context. It also checks sampling and cache reuse.

`make test-nds` runs the ROM in headless DeSmuME. GDB injects key events at
the input handler, runs the example, prints timing and available heap space,
then exercises cancellation and reset. It saves the first prediction to
`build/arm9-logits.bin` for an exact comparison with Python. The test needs
port 3333 and can take several minutes.

With the 2,024,840-byte model and “Once upon a time” (four prompt tokens),
the first ROM generated 64 tokens. All 2,048 first-step logits matched Python.

| DeSmuME measurement | Result |
|---|---:|
| ROM size | 2,194,944 bytes |
| ARM9 ELF text, data and BSS | 2,443,400 bytes |
| INT8 key/value cache including scales | 288 KiB |
| Heap space remaining after generation | 1,705,100 bytes |
| Time to first token | 3.09 s |
| Next 63 tokens | 55.16 s (1.14 tokens/s) |

The cache is included in BSS and requires no allocation as the story grows.
Heap space is measured with `getHeapLimit() - getHeapEnd()` after the run.
Times use emulated DS timers and include screen updates. Physical hardware
timing and stylus input still need testing.

## Building and debugging

`source env.sh` sets the BlocksDS paths and adds the local tools to this shell.
The [BlocksDS SDK](https://blocksds.skylyrac.net/docs/) includes libnds, ARM
GCC/G++, binutils, asset tools, ndstool, templates and examples under
`$BLOCKSDS`. Use Make in a BlocksDS project. For source-level debugging,
build from clean objects with `CFLAGS='-g -Og' CXXFLAGS='-g -Og' make`.

The launchers load the environment automatically. Supply a ROM and the
matching unstripped ELF from the same build.

```bash
./run.sh chat-nds.nds
./debug.sh chat-nds.nds build/chat-nds.elf
./debug.sh --arm7 chat-nds.nds "$BLOCKSDS/sys/arm7/main_core/arm7_maxmod.elf"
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
./debug.sh chat-nds.nds build/chat-nds.elf -batch -ex 'break main' -ex continue -ex 'info registers' -ex disconnect
```

GDB may report a missing SDK startup assembly file before reaching application
code. Run from the build's original working directory for relative source paths.
See the [BlocksDS debugging guide](https://blocksds.skylyrac.net/docs/guides/debugging/)
for more on selecting CPU symbols.

## Training on the host

Training is independent of the DS SDK. From `chat-nds`, use the following
commands on x86-64 Linux with curl, unzip, sha256sum and Bash. The training
setup installs uv locally and uses the locked Python 3.12–3.14 dependencies.
Choose `cpu` or `cuda` (CUDA 12.8 wheels, requires a compatible NVIDIA driver).

```bash
cd training
./setup.sh cpu
source .venv/bin/activate
python -m unittest -v
```

The tests use temporary synthetic stories. After CUDA setup, run
`TEST_DEVICE=cuda python -m unittest -v` to exercise the GPU. Training and evaluation
select CUDA when available. Use `--device cpu` or `--device cuda` to override.

### Prepare and train

To download only the training text, run `python prepare.py --download-only train`.
This verifies the SHA-256 checksum and saves `data/raw/train.txt` without
tokenizing it. Use `--download-only valid` for the validation split. The
`--download` command below reuses files that pass the checksum check.

The following commands start a real run. The first downloads both complete
[TinyStories V2 files](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main)
(about 2.25 GB combined) and verifies their SHA-256 hashes. Only the first
20 million training targets are prepared by default.

```bash
python prepare.py --download
python train.py --out runs/base.pt
python evaluate.py runs/base.pt
python evaluate.py runs/base.pt --int4
```

To use local data, replace `--download` with `--local PATH`. The directory
must contain UTF-8 `train.txt` and `valid.txt` with `<|endoftext|>` separators.
Validation skips the opening fragment. The byte-level BPE tokenizer learns
up to 2,048 tokens from the first 10,000 training stories. Preparation saves
the tokenizer, little-endian uint16 streams, checksums and fixed prompts in
`data/`. Use `--tokens` and `--valid-stories` to change the preparation limits.

The decoder trains on shuffled batches of 32 windows of 256 tokens. It uses
AdamW, a constant learning rate of 0.0003 and gradient clipping at 1.0.
`--tokens` sets a cumulative target rounded down to full batches. Larger
targets repeat the prepared data. To train on more distinct tokens, prepare
a larger stream before starting, then set the initial training target explicitly.

Checkpoints include the floating-point weights, AdamW state, step, seed,
training settings and data hashes. Each save replaces the previous checkpoint
atomically, every 250 steps and at completion. To continue an interrupted run
use `python train.py --resume runs/base.pt`. Resume restores saved settings
and reconstructs the minibatch order. Pass a larger `--tokens` target to
extend a run beyond its original budget.

### Quantization and export

Compare the baseline and rounded weights before fine-tuning. This example
starts a separate two-million-token run from the baseline with a fresh
optimizer and a default QAT learning rate of 0.00003.

```bash
python train.py --init runs/base.pt --qat --tokens 2000000 --out runs/qat.pt
python evaluate.py runs/qat.pt --int4
python export.py runs/qat.pt --out runs/export
```

QAT simulates weight rounding and clipping with straight-through gradients.
Evaluation without `--int4` always uses the floating-point weights. Add
`--group 32` to compare against the default 64 weights per scale. Evaluation
and export inherit the training group size unless overridden.

### Story sampling

`evaluate.py` reports [bits per byte](../README.md#continuation-benchmark)
and continues three fixed openings. Each step samples from the 20 highest
logits at temperature 0.8. Lower temperatures favor the strongest candidates.
Use `--greedy` for the original highest-score choice. Sampling only affects
generated text. Validation always scores the full vocabulary.

```bash
python evaluate.py runs/qat.pt --int4 --temperature 0.8 --top-k 20 --seed 42
python evaluate.py runs/qat.pt --int4 --greedy --prompt "Once upon a time"
python compare_sampling.py runs/qat.pt
```

The default seed is 42. Change it for a different draw. To reproduce a run,
keep the device, software, prompt order and batch size fixed. Repeat
`--prompt` for multiple openings. Each completion stops at the end-of-story
token, 64 generated tokens or the 256-token context limit.

The comparison script uses the checkpoint's simulated INT4 weights and the
first 16 tokens of each of 64 validation stories. It saves greedy outputs and
samples for seeds 42, 43 and 44 to `runs/sampling.json`. Each run counts
distinct words across the generated text and stories that repeat at least
one four-word sequence. Both measures ignore case and exclude the prompts.

### Export format

The exporter rejects images larger than 2 MiB and checks every unpacked
weight against the simulated model. It writes four files under `runs/export/`.

- `model.bin` starts with ASCII `CNDS`, uint16 version 1 and uint16 group size.
  Integers are little-endian. Each row-major matrix stores two signed INT4
  values per byte (first in the low nibble, range −7 to 7), followed by
  unsigned 16-bit group scales divided by 65,536. Layer normalization gains
  use signed 16-bit values divided by 4,096. The tied token table appears once.
- `layout.json` lists the byte offsets, lengths and shapes for each tensor.
- `tokenizer.json` is the host tokenizer for the matching checkpoint.
- `reference.json` contains test token IDs and the desktop integer decoder's
  expected final logits in units of 1/4096.

The desktop reference uses INT8 projection inputs, INT32 group dot products,
wider fixed-point reductions and lookup tables for GELU and softmax. Export
prints the logit error relative to weight-only simulation. These checks cover
the weight format and desktop arithmetic. The [runtime checks](#runtime-checks)
also exercise the packed decoder in the ROM.
