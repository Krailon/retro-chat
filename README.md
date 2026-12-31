# RetroChat
Tiny quantized LLMs running on retro gaming hardware. A juxtaposition of old and new technology.

# Roadmap & Progress
- [x] ChatNDS
- [ ] ChatGBA
- [ ] ChatGBC
- hopefully more

# Architecture
Standard transformer architecture without Mixture of Experts (MoE).
Similar to GPT-2.

## ChatNDS

The [first runnable ROM](chat-nds/README.md#build-and-run-chatnds) generates
TinyStories continuations offline on the ARM9. Enter a prompt on the touchscreen
or press X to start with “Once upon a time”. The model stays packed in memory
and the top screen shows each new token as it arrives.

- BlocksDS 2.1.0 SDK and libnds
- ARM GCC/G++ 16.2.0
- ROM packaging and asset conversion tools
- DeSmuME CLI with headless emulation
- GDB 17.1 with ARM9 and ARM7 debugging

### Training pipeline

The [Python training tools](chat-nds/README.md#training-on-the-host) use
PyTorch, Hugging Face Tokenizers and NumPy in a project-local uv environment.
To check the pipeline on a small synthetic fixture without downloading stories,
run these commands from the repository root.

```bash
cd chat-nds/training
./setup.sh cpu  # or ./setup.sh cuda
.venv/bin/python -m unittest -v
```

Train a floating-point baseline first, then compare rounded INT4 weights
with quantization-aware fine-tuning on the same validation stories. The
exporter checks the 2 MiB weight limit and compares a desktop integer
decoder against the simulated INT4 model. The ARM9 and host C decoder use
the same integer operations and are checked against the Python reference.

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

The first ROM uses the 32-weight group export and a 288 KiB cache including
scales. It leaves about 1.63 MiB of heap capacity in DeSmuME. See the
[runtime checks](chat-nds/README.md#runtime-checks) for measurements.
Physical DS performance remains unverified.

### INT4 Transformer literature review

**Start near 3.6 million weights.** With one 16-bit scale per 64 weights,
4 million INT4 weights take 2,125,000 bytes, already over the 2 MiB budget.

#### Evidence at this scale

[TinyStories](https://arxiv.org/abs/2305.07759) showed that models under
10 million parameters can generate coherent stories after training on
synthetic children's stories. The [Bytes per Token model card](https://huggingface.co/alikup-ai/bytes-per-token)
reports a 3.4M-parameter decoder running on an ESP32-S3 with group-wise INT4
quantization-aware training and shared input/output embeddings. It continues
stories but struggles with questions and instructions. Its [implementation](https://github.com/alikup-ai/bytes-per-token)
uses ESP32-specific vector instructions and flash storage, so DS throughput
and conversational quality remain open questions.

#### Techniques to test on the ARM9

- **Quantization.** Start with simple rounding per group. Compare it with
  [GPTQ](https://arxiv.org/abs/2210.17323), which uses calibration examples
  to compensate for weight rounding after training. If quality drops, try
  [quantization-aware training](https://arxiv.org/abs/2305.17888) by simulating
  the target rounding and clipping during fine-tuning. Both papers evaluated
  much larger models, so compare the methods on the same small checkpoint.
- **Integer inference.** Pack two signed weights per byte. Unpack them inside
  the dot product, multiply by INT8 activations and accumulate each group in
  INT32. [Rescale](https://arxiv.org/abs/1712.05877) group sums to a common
  fixed-point scale before adding them. [I-BERT](https://arxiv.org/abs/2101.01321)
  provides integer approximations for GELU, softmax and layer normalization
  tested on RoBERTa. Check rounding and overflow against a desktop reference.
- **Memory reuse.** [Tie the token embedding and output matrices](https://arxiv.org/abs/1608.05859)
  to store one copy. With [grouped-query attention](https://arxiv.org/abs/2305.13245),
  several query heads share each key/value head, reducing cache storage.

#### Decoder used for training

The dense decoder uses 8 layers, width 192, feed-forward width
768, 6 query heads, 2 key/value heads and 32 values per head. It has 2,048
tokens in its vocabulary and 256 learned position embeddings.

| Component | Calculation | Storage |
|---|---|---:|
| INT4 matrices and embeddings | 3,588,096 weights × ½ byte | 1,752 KiB |
| Fixed-point scales | 56,064 groups × 2 bytes | 109.5 KiB |
| Layer normalization and file header | 17 × 192 gains × 2 bytes + 8 bytes | 6,536 bytes |
| **Packed weight image** | **64 weights per scale** | **1,912,712 bytes** |
| INT8 key/value cache | 2 × 8 layers × 256 tokens × 2 heads × 32 bytes | 256 KiB |

The same cache with six key/value heads would need 768 KiB. Both estimates
exclude cache scales. Groups of 32 increase the weight image to 2,024,840 bytes.
Tokenizer data and runtime buffers have separate budgets.

#### Validation

Compare INT4 and floating-point models on the same
[continuation benchmark](#continuation-benchmark). Test groups of 32 and 64 weights. Measure packed
size, peak RAM, time to first token and tokens per second at short and full
context on a DS or DS Lite. Compare INT4 and INT8 dot products at the same
matrix dimensions to measure the cost of unpacking on the ARM9.

## ChatGPA
TODO

## ChatGBC
TODO

# Training Data

## ChatNDS

Use [TinyStories V2 (GPT-4)](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main)
for **English story continuation**. Its short stories and simple vocabulary
give a small model a focused task. The [Bytes per Token project](https://huggingface.co/alikup-ai/bytes-per-token)
trained a 3.4M-parameter INT4 model on 20 million tokens from this dataset,
close to our proposed model size. Question answering is outside this first run.

Train a 2,048-token byte-level BPE tokenizer on training text only. Start with
20 million tokens from `TinyStoriesV2-GPT4-train.txt` in 256-token windows,
separating stories with `<|endoftext|>`. Extend to 70 million tokens total
if validation still improves. If continuations keep repeating stock phrases,
test [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories)
at the same token budget.

### Continuation benchmark

Follow the [open-source Bytes per Token benchmark](https://github.com/alikup-ai/bytes-per-token)
(`bench_pc.py`). Skip the opening fragment of `TinyStoriesV2-GPT4-valid.txt`,
append `<|endoftext|>` to each of the first 5,000 complete stories, and score
non-overlapping 256-token windows. As in the reference script, drop the last
incomplete window and divide total next-token loss in bits by the UTF-8 byte
count of all selected stories, excluding separators. Lower is better.

### Story generation

The [host evaluator](chat-nds/README.md#story-sampling) defaults to Top-K 20
with temperature 0.8. We tested the fine-tuned INT4 model (32 weights per
scale) on 64 held-out openings with up to 64 new tokens per story.

| Decoding | Stories repeating a four-word phrase | Distinct words | Total words |
|---|---:|---:|---:|
| Greedy | 38/64 | 222 | 3,189 |
| Top-K, seed 42 | 17/64 | 438 | 3,121 |
| Top-K, seed 43 | 15/64 | 417 | 3,173 |
| Top-K, seed 44 | 13/64 | 420 | 3,158 |

The first opening ended with “there was a big”. Greedy decoding introduced
a red ball, seed 43 a strong man, and seed 44 a soft dog named Spot.
Sampling reduced repetition, but characters and events can still change
abruptly. Validation stayed at 0.87042 bits per byte for this checkpoint.
