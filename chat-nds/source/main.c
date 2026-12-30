#include <nds.h>
#include <stdio.h>
#include <string.h>
#include "runtime.h"

static PrintConsole screen;
static char prompt[CONTEXT], story[CONTEXT + MAX_NEW * 32];
static uint16_t ids[CONTEXT];
static int32_t logits[VOCAB];
static uint32_t seed = 42;
static volatile unsigned stop_keys;
static struct {
    unsigned first_ms, decode_ms, samples, free_bytes;
} stats;

// Latch even short button presses while the ARM9 is inside a matrix multiply.
static void on_vblank(void)
{
    stop_keys |= ~REG_KEYINPUT & (KEY_B | KEY_SELECT);
}

static bool cancelled(void)
{
    return stop_keys != 0;
}

static void line(int row, ConsoleColor color, const char *text)
{
    consoleSetCursor(&screen, 1, row);
    consoleSetColor(&screen, color);
    printf("%s", text);
}

// Wrap at word boundaries, showing the newest lines when the page fills.
static void show_story(bool editing)
{
    enum { ROWS = 16, COLS = 30 };
    static char rows[ROWS][COLS+1];
    int row = 0, col = 0;
    const char *p = story;
    while (*p) {
        if (*p == '\n' || col == COLS ||
            (col && p[-1] == ' ' && strcspn(p, " \n") > (size_t)(COLS - col))) {
            rows[row % ROWS][col] = 0;
            row++;
            col = 0;
            if (*p == '\n' || *p == ' ') p++;
            continue;
        }
        rows[row % ROWS][col++] = *p++;
    }
    if (editing && col < COLS) rows[row % ROWS][col++] = '_';
    rows[row % ROWS][col] = 0;
    int start = row >= ROWS ? row - ROWS + 1 : 0;
    for (int i = start; i <= row; i++)
        line(3 + i - start, CONSOLE_WHITE, rows[i % ROWS]);
}

static void render(const char *status, bool running)
{
    consoleClear();
    line(1, CONSOLE_LIGHT_CYAN, "ChatNDS           TinyStories");
    show_story(!running && !strcmp(prompt, story));
    line(20, CONSOLE_LIGHT_YELLOW, status);
    if (running) {
        line(22, CONSOLE_LIGHT_GRAY, "B Stop           SELECT Clear");
    } else {
        line(22, CONSOLE_LIGHT_GRAY, "A/Enter Go  X Example  SEL Clr");
    }
}

// Map common UTF-8 curly quotes to the console font, filtering control bytes.
static void append_token(int id)
{
    int n;
    const uint8_t *s = piece(id, &n);
    size_t end = strlen(story);
    for (int i = 0; i < n && end < sizeof(story) - 1; i++) {
        int c = s[i];
        if (c == 0xe2 && i+2 < n && s[i+1] == 0x80 &&
            (s[i+2] == 0x99 || s[i+2] == 0x9c || s[i+2] == 0x9d)) {
            c = s[i+2] == 0x99 ? '\'' : '"';
            i += 2;
        }
        story[end++] = (c == '\n' || (c >= 32 && c <= 126)) ? c : '?';
    }
    story[end] = 0;
}

static void clear_prompt(void)
{
    prompt[0] = story[0] = 0;
    render("Type a story opening", false);
}

static void generate(void)
{
    char status[64];
    stats.samples = stats.first_ms = stats.decode_ms = 0;
    stop_keys = 0;
    strcpy(story, prompt);
    // Time one forward pass at a time. A long prompt can outlast the
    // 32-bit timer, which wraps after about 128 seconds.
    cpuStartTiming(0);
    int n = encode(prompt, ids);
    for (int pos = 0; pos < CONTEXT-1 && stats.samples < MAX_NEW; pos++) {
        if (pos) cpuStartTiming(0);
        if (pos < n)
            snprintf(status, sizeof(status), "Reading %d/%d", pos+1, n);
        else
            snprintf(status, sizeof(status), "Writing %u/%d", stats.samples, MAX_NEW);
        render(status, true);
        bool prefill = pos+1 < n;
        if (!decode(ids[pos], pos, prefill ? NULL : logits, cancelled) || cancelled()) {
            cpuEndTiming();
            break;
        }
        if (prefill) {
            stats.first_ms += timerTicks2msec(cpuEndTiming());
            continue;
        }
        int id = sample(logits, &seed);
        unsigned elapsed = timerTicks2msec(cpuEndTiming());
        if (stats.samples == 0) stats.first_ms += elapsed;
        else stats.decode_ms += elapsed;
        stats.samples++;
        if (id == EOT) break;
        ids[pos+1] = id;
        append_token(id);
    }
    stats.free_bytes = getHeapLimit() - getHeapEnd();
    if (stop_keys & KEY_SELECT) {
        clear_prompt();
        return;
    }
    if (cancelled()) {
        strcpy(status, "Stopped. A tries again.");
    } else {
        unsigned ms = stats.samples > 1 ? stats.decode_ms / (stats.samples-1) : 0;
        snprintf(status, sizeof(status), "First %ums   %ums/token", stats.first_ms, ms);
    }
    render(status, false);
}

// A separate entry point also lets headless GDB tests drive the real UI.
__attribute__((noipa))
static void handle_input(unsigned keys, int key)
{
    size_t len = strlen(prompt);
    if (keys & KEY_SELECT) {
        clear_prompt();
        return;
    }
    if (keys & KEY_X) {
        strcpy(prompt, "Once upon a time");
        generate();
        return;
    }
    if (key == DVK_ENTER || (keys & KEY_A)) {
        if (len) generate();
        return;
    }
    if (key == DVK_BACKSPACE && len) {
        prompt[--len] = 0;
    } else if (key >= 32 && key <= 126 && len < sizeof(prompt)-1) {
        prompt[len++] = key;
        prompt[len] = 0;
    } else {
        return;
    }
    strcpy(story, prompt);
    render(len == sizeof(prompt)-1 ? "Prompt full" : "Type a story opening", false);
}

int main(void)
{
    videoSetMode(MODE_0_2D);
    videoSetModeSub(MODE_0_2D);
    vramSetBankA(VRAM_A_MAIN_BG);
    vramSetBankC(VRAM_C_SUB_BG);
    consoleInit(&screen, 0, BgType_Text4bpp, BgSize_T_256x256, 31, 0, true, true);
    keyboardDemoInit();
    keyboardShow();
    consoleSelect(&screen);
    irqSet(IRQ_VBLANK, on_vblank);
    clear_prompt();
    while (1) {
        swiWaitForVBlank();
        scanKeys();
        handle_input(keysDown(), keyboardUpdate());
    }
}
