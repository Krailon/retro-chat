#include "runtime.h"
#include <stddef.h>

enum { WIDTH = 192, FF = 768, DIM = 32, HEADS = 6, KV = 2, LAYERS = 8 };
typedef struct { unsigned norm1, qkv, out, norm2, up, down; } Block;
#include "decoder.inc"

extern const uint8_t model[];

typedef struct {
    int8_t k[DIM], v[DIM];
    int32_t ks, vs;
} Entry;

// The DS has a small stack. Keep the KV cache and reusable workspace in BSS.
static Entry cache[LAYERS][KV][CONTEXT];
static int32_t x[WIDTH], tmp[WIDTH], projected[WIDTH], qkv[WIDTH + 2*KV*DIM], hidden[FF];
static int8_t input[FF];
static int32_t scores[CONTEXT];

// Match Python floor((x + d/2) / d), including negative ties.
static int32_t divide(int64_t value, int32_t d)
{
    if (value < 0)
        return -(int32_t)((-value + (d - 1) / 2) / d);
    return (value + d / 2) / d;
}

static int32_t quantize(const int32_t *src, int8_t *dst, int n)
{
    int32_t peak = 0;
    for (int i = 0; i < n; i++) {
        int32_t mag = src[i] < 0 ? -src[i] : src[i];
        if (mag > peak) peak = mag;
    }
    int32_t step = peak ? (peak + 126) / 127 : 1;
    for (int i = 0; i < n; i++)
        dst[i] = divide(src[i], step);
    return step;
}

static inline int low(int b) { return ((b & 15) ^ 8) - 8; }
static inline int high(int b) { return (int8_t)b >> 4; }

// Scales follow the whole matrix. Only expand nibbles in registers.
static void linear(unsigned offset, const int32_t *src, int cols, int32_t *dst, int rows)
{
    const uint8_t *codes = model + offset;
    const uint16_t *scale = (const uint16_t *)(codes + rows * cols / 2);
    int32_t step = quantize(src, input, cols);
    for (int r = 0; r < rows; r++) {
        int64_t sum = 0;
        for (int c = 0; c < cols; c += GROUP) {
            int32_t dot = 0;
            for (int j = 0; j < GROUP; j += 2) {
                int b = *codes++;
                dot += low(b) * input[c+j] + high(b) * input[c+j+1];
            }
            sum += (int64_t)dot * *scale++;
        }
        dst[r] = divide(sum * step, 65536);
    }
}

static void embed(unsigned offset, int rows, int id, int32_t *dst)
{
    const uint8_t *codes = model + offset + id * WIDTH / 2;
    const uint16_t *scale = (const uint16_t *)(model + offset + rows * WIDTH / 2);
    scale += id * (WIDTH / GROUP);
    for (int i = 0; i < WIDTH; i += 2) {
        int b = *codes++;
        dst[i] = divide(low(b) * scale[i / GROUP], 16);
        dst[i+1] = divide(high(b) * scale[i / GROUP], 16);
    }
}

static int32_t isqrt64(uint64_t n)
{
    uint64_t result = 0;
    for (uint64_t bit = UINT64_C(1) << 62; bit; bit >>= 2) {
        if (n >= result + bit) {
            n -= result + bit;
            result = (result >> 1) + bit;
        } else {
            result >>= 1;
        }
    }
    return result;
}

static void norm(unsigned offset)
{
    const int16_t *gain = (const int16_t *)(model + offset);
    int64_t sum = 0;
    for (int i = 0; i < WIDTH; i++) sum += x[i];
    int32_t mean = divide(sum, WIDTH);
    sum = 0;
    for (int i = 0; i < WIDTH; i++) {
        tmp[i] = x[i] - mean;
        sum += (int64_t)tmp[i] * tmp[i];
    }
    int32_t stddev = isqrt64((sum + WIDTH/2) / WIDTH + 168);
    for (int i = 0; i < WIDTH; i++)
        tmp[i] = divide((int64_t)tmp[i] * gain[i], stddev);
}

static void attention(int layer, int pos)
{
    for (int g = 0; g < KV; g++) {
        Entry *entry = &cache[layer][g][pos];
        entry->ks = quantize(qkv + WIDTH + g*DIM, entry->k, DIM);
        entry->vs = quantize(qkv + WIDTH + (KV+g)*DIM, entry->v, DIM);
    }
    for (int h = 0; h < HEADS; h++) {
        const Entry *past = cache[layer][h / (HEADS / KV)];
        int8_t q[DIM];
        int32_t qs = quantize(qkv + h*DIM, q, DIM);
        int32_t peak = INT32_MIN;
        for (int t = 0; t <= pos; t++) {
            int32_t dot = 0;
            for (int j = 0; j < DIM; j++) dot += q[j] * past[t].k[j];
            scores[t] = divide((int64_t)dot * qs * past[t].ks * ATTN_SCALE, 4096 * 65536);
            if (scores[t] > peak) peak = scores[t];
        }
        int64_t sums[DIM] = {0};
        int32_t total = 0;
        for (int t = 0; t <= pos; t++) {
            int index = divide((int64_t)peak - scores[t], 16);
            int32_t weight = exp_table[index > 4096 ? 4096 : index];
            total += weight;
            int64_t scaled = (int64_t)weight * past[t].vs;
            for (int j = 0; j < DIM; j++)
                sums[j] += scaled * past[t].v[j];
        }
        for (int j = 0; j < DIM; j++) tmp[h*DIM+j] = divide(sums[j], total);
    }
}

bool decode(int id, int position, int32_t *logits, bool (*cancel)(void))
{
    if ((unsigned)id >= VOCAB || (unsigned)position >= CONTEXT) return false;
    embed(TOKEN, VOCAB, id, x);
    embed(POSITION, CONTEXT, position, tmp);
    for (int i = 0; i < WIDTH; i++) x[i] += tmp[i];
    for (int l = 0; l < LAYERS; l++) {
        if (cancel && cancel()) return false;
        const Block *block = &blocks[l];
        norm(block->norm1);
        linear(block->qkv, tmp, WIDTH, qkv, WIDTH + 2*KV*DIM);
        attention(l, position);
        linear(block->out, tmp, WIDTH, projected, WIDTH);
        for (int i = 0; i < WIDTH; i++) x[i] += projected[i];
        norm(block->norm2);
        linear(block->up, tmp, WIDTH, hidden, FF);
        for (int i = 0; i < FF; i++) {
            int index = divide(hidden[i], 16);
            if (index <= 1536) hidden[i] = gelu[index < -1536 ? 0 : index + 1536];
        }
        linear(block->down, hidden, FF, projected, WIDTH);
        for (int i = 0; i < WIDTH; i++) x[i] += projected[i];
    }
    if (logits) {
        norm(NORM);
        linear(TOKEN, tmp, WIDTH, logits, VOCAB);
    }
    return true;
}

int sample(const int32_t *logits, uint32_t *seed)
{
    enum { K = 20 };
    int top[K], count = 0;
    for (int i = 0; i < VOCAB; i++) {
        if (count == K && logits[i] <= logits[top[K-1]]) continue;
        int j = count < K ? count++ : K-1;
        while (j && logits[i] > logits[top[j-1]]) {
            top[j] = top[j-1];
            j--;
        }
        top[j] = i;
    }
    uint32_t total = 0, cumulative[K];
    for (int j = 0; j < K; j++) {
        // Convert Q12 logit differences to 1/256 steps at temperature 4/5.
        int64_t delta = (int64_t)logits[top[0]] - logits[top[j]];
        int index = divide(delta * 5, 64);
        total += exp_table[index > 4096 ? 4096 : index];
        cumulative[j] = total;
    }
    *seed = *seed * 1664525u + 1013904223u;
    uint32_t draw = ((uint64_t)*seed * total) >> 32;
    int j = 0;
    while (draw >= cumulative[j]) j++;
    return top[j];
}
