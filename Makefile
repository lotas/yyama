PREFIX  ?= $(HOME)/.local
BINDIR  ?= $(PREFIX)/bin
SCRIPTS := yyama

.PHONY: install uninstall list test help

help:
	@echo "make install     symlink $(SCRIPTS) into $(BINDIR)"
	@echo "make uninstall   remove the symlinks"
	@echo "make list        show available models (llama.cpp + MLX)"
	@echo "make test        run the shell tests (no llama.cpp / uvx needed)"
	@echo
	@echo "Override the destination with: make install PREFIX=/usr/local"

install:
	@mkdir -p $(BINDIR)
	@for s in $(SCRIPTS); do \
		chmod +x "$(abspath .)/$$s"; \
		ln -sf "$(abspath .)/$$s" "$(BINDIR)/$$s"; \
		echo "linked $(BINDIR)/$$s -> $(abspath .)/$$s"; \
	done
	@case ":$$PATH:" in *":$(BINDIR):"*) ;; \
		*) echo "note: $(BINDIR) is not on your PATH; add it to your shell profile." ;; \
	esac

uninstall:
	@for s in $(SCRIPTS); do \
		if [ -L "$(BINDIR)/$$s" ]; then rm "$(BINDIR)/$$s" && echo "removed $(BINDIR)/$$s"; \
		else echo "nothing to remove at $(BINDIR)/$$s"; fi; \
	done

list:
	@./yyama list

test:
	@./tests/launch_test.sh
	@./tests/connect_test.sh
