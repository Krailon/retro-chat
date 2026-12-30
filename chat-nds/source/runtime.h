#pragma once
#include <stdbool.h>
#include <stdint.h>

enum { VOCAB = 2048, CONTEXT = 256, EOT = 0, MAX_NEW = 64 };

// Printable ASCII input, at most 255 bytes. Returns zero for invalid input.
int encode(const char *text, uint16_t ids[CONTEXT]);
const uint8_t *piece(int id, int *length);

// One shared decoder. Start at position zero to discard the previous cache.
// Pass NULL for logits while processing all but the last prompt token.
// The optional callback can cancel between layers. Restart after cancellation.
bool decode(int id, int position, int32_t *logits, bool (*cancel)(void));
int sample(const int32_t *logits, uint32_t *seed);
