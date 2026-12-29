# RetroChat
Tiny quantized LLMs running on retro gaming hardware. A juxtaposition of old and new technology.

# Roadmap & Progress
- [] ChatNDS
- [] ChatGBA
- [] ChatGBC
- hopefully more

# Architecture
Standard transformer architecture without Mixture of Experts (MoE).
Similar to GPT-2.

## ChatNDS
- BlocksDS 2.1.0 SDK and libnds
- ARM GCC/G++ 16.2.0
- ROM packaging and asset conversion tools
- DeSmuME CLI with headless emulation
- GDB 17.1 with ARM9 and ARM7 debugging

### Hardware limits

Target the original DS and DS Lite. Use standard DS mode on the DSi and DSi XL
so the same model runs without extra RAM or a faster CPU.

| Resource | DS-mode limit |
|---|---:|
| ARM9 / ARM7 | ~67 MHz / ~33.5 MHz |
| Hardware floating point | None |
| Main RAM | 4 MiB |
| Main RAM after the 48 KiB system reservation | 4,048 KiB |
| BlocksDS ARM9 code and static data | 3.5 MiB |
| VRAM, budgeted separately for graphics | 656 KiB |

The [ARM9 linker limit](https://github.com/blocksds/sdk/blob/master/sys/crts/ds_arm9.mem)
falls within the [main RAM budget](https://blocksds.skylyrac.net/docs/internal/memory_map/).
Code, static data and the runtime heap share that space.

### Proposed memory budget

| Allocation | Budget |
|---|---:|
| Packed weights, embeddings and quantization metadata | 2,048 KiB |
| Attention key/value cache | 512 KiB |
| Activations, scratch buffers and tokenizer | 512 KiB |
| Application, UI, system reservation and safety margin | 1,024 KiB |
| **Total** | **4,096 KiB** |

Start with **3–4 million INT4 parameters** and keep the weights packed in RAM.
Use [integer arithmetic](https://blocksds.skylyrac.net/docs/guides/optimization_guide/)
on the [ARM9](https://www.copetti.org/writings/consoles/nintendo-ds/).

| Weight precision | Maximum parameters in 2 MiB before metadata |
|---|---:|
| INT8 | 2,097,152 |
| INT4 | 4,194,304 |
| INT2 | 8,388,608 |

The BlocksDS keyboard example left 3.91 MiB of heap capacity in DeSmuME.
Peak memory use and generation speed still need testing on a physical DS.

## ChatGPA
TODO

## ChatGBC
TODO

# Training Data
TBD
