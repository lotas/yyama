PREFIX  ?= $(HOME)/.local
BINDIR  ?= $(PREFIX)/bin
SCRIPT  := yyama
TARGET  := $(BINDIR)/$(SCRIPT)
SRC     := $(abspath $(SCRIPT))

.PHONY: install uninstall list help

help:
	@echo "make install     symlink ./$(SCRIPT) into $(BINDIR)"
	@echo "make uninstall   remove the symlink"
	@echo "make list        show available models"
	@echo
	@echo "Override the destination with: make install PREFIX=/usr/local"

install: $(SCRIPT)
	@chmod +x $(SRC)
	@mkdir -p $(BINDIR)
	@ln -sf $(SRC) $(TARGET)
	@echo "linked $(TARGET) -> $(SRC)"
	@case ":$$PATH:" in *":$(BINDIR):"*) ;; \
		*) echo "note: $(BINDIR) is not on your PATH; add it to your shell profile." ;; \
	esac

uninstall:
	@if [ -L "$(TARGET)" ]; then rm "$(TARGET)" && echo "removed $(TARGET)"; \
	else echo "nothing to remove at $(TARGET)"; fi

list: $(SCRIPT)
	@./$(SCRIPT) list
