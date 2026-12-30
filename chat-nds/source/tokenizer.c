#include "runtime.h"
#include <string.h>

typedef struct { uint16_t left, right, id; } Merge;
#include "tokenizer.inc"

const uint8_t *piece(int id, int *length)
{
    *length = offsets[id+1] - offsets[id];
    return pieces + offsets[id];
}

static int lookup(int left, int right)
{
    int lo = 0, hi = sizeof(merges) / sizeof(merges[0]);
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        Merge m = merges[mid];
        if (left == m.left && right == m.right) return m.id;
        if (left < m.left || (left == m.left && right < m.right)) hi = mid;
        else lo = mid + 1;
    }
    return VOCAB;
}

static int merge(uint16_t *ids, int n)
{
    // Token IDs increase in merge priority order. Resolve ties left to right.
    while (n > 1) {
        int best = VOCAB, pos = 0;
        for (int i = 0; i+1 < n; i++) {
            int id = lookup(ids[i], ids[i+1]);
            if (id < best) {
                best = id;
                pos = i;
            }
        }
        if (best == VOCAB) break;
        ids[pos] = best;
        memmove(ids + pos+1, ids + pos+2, (n - pos - 2) * sizeof(*ids));
        n--;
    }
    return n;
}

static int category(char c)
{
    if (c == ' ') return 0;
    if (c >= '0' && c <= '9') return 1;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 2;
    return 3;
}

// ByteLevel's word, digit, punctuation, contraction and whitespace matches
// restricted to characters available on the DS keyboard.
static int span(const char *s, int n)
{
    if (s[0] == '\'' && n >= 2) {
        if (strchr("stdm", s[1])) return 2;
        if (n >= 3 && (!memcmp(s+1, "re", 2) || !memcmp(s+1, "ve", 2)
                      || !memcmp(s+1, "ll", 2))) return 3;
    }
    int i = 0;
    while (i < n && s[i] == ' ') i++;
    if (i == n) return n;
    if (i > 1) return i - 1;
    int type = category(s[i]);
    while (i < n && category(s[i]) == type) i++;
    return i;
}

int encode(const char *text, uint16_t ids[CONTEXT])
{
    const char marker[] = "<|endoftext|>";
    size_t length = strlen(text);
    if (length >= CONTEXT) return 0;
    for (size_t i = 0; i < length; i++)
        if (text[i] < 32 || text[i] > 126) return 0;
    int count = 0;
    while (*text) {
        const char *end = strstr(text, marker);
        if (!end) end = text + strlen(text);
        while (text < end) {
            int n = span(text, end - text);
            for (int j = 0; j < n; j++) ids[count+j] = byte_ids[(unsigned char)text[j]];
            count += merge(ids + count, n);
            text += n;
        }
        if (*text) {
            ids[count++] = EOT;
            text += sizeof(marker) - 1;
        }
    }
    return count;
}
