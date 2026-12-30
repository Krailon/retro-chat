ifndef BLOCKSDS
$(error Run 'source env.sh' in chat-nds first)
endif

NAME := chat-nds
GAME_TITLE := ChatNDS
GAME_SUBTITLE := TinyStories
GAME_AUTHOR := RetroChat
INCLUDEDIRS := build
CFLAGS += -g

include $(BLOCKSDS)/sys/default_makefiles/rom_arm9/Makefile

EXPORT := training/runs/export
TABLES := build/decoder.inc build/tokenizer.inc
$(TABLES) &: assets.py $(EXPORT)/layout.json $(EXPORT)/model.bin $(EXPORT)/tokenizer.json
	python3 assets.py

$(BUILDDIR)/source/model.s.o: $(EXPORT)/model.bin
$(BUILDDIR)/source/decoder.arm.c.o: build/decoder.inc
$(BUILDDIR)/source/tokenizer.c.o: build/tokenizer.inc

CORE := source/decoder.arm.c source/tokenizer.c source/model.s
build/runtime.so: $(CORE) source/runtime.h $(TABLES) $(EXPORT)/model.bin
	cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -shared -Ibuild $(CORE) -o $@

.PHONY: test
test: build/runtime.so
	PYTHONPATH=training training/.venv/bin/python tests/runtime.py

.PHONY: test-nds
test-nds: $(ROM)
	NDS_HEADLESS=1 timeout -k 5 300 ./debug.sh $(ROM) $(ELF) -batch -x tests/demo.gdb
	PYTHONPATH=training training/.venv/bin/python tests/arm9.py
