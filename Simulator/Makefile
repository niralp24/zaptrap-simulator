# ZapTrap simulator Makefile -- run `make help` to see the targets.

# ---- Configuration -----------------------------------------------------------
PYTHON      := python3
VENV_DIR    := .venv
OUTPUT_DIR  := output

# Sentinel files showing what has been provisioned.
HOST_STAMP  := .zaptrap-host-installed
VENV_STAMP  := $(VENV_DIR)/.installed

# PEP 668 systems refuse --user installs, so fall back to --break-system-packages.
PIP_INSTALL := $(PYTHON) -m pip install --user --upgrade
PIP_INSTALL_FALLBACK := $(PYTHON) -m pip install --user --break-system-packages --upgrade

# Use the venv's python if there is one, otherwise the host's.
PYTHON_RUN  := $(shell if [ -x "$(VENV_DIR)/bin/python" ]; then \
                   echo "$(VENV_DIR)/bin/python"; \
               else \
                   echo "$(PYTHON)"; \
               fi)

# Default target: show help.
.DEFAULT_GOAL := help

.PHONY: help setup setup-venv list run run-all test docs clean clean-venv \
        check-name check-installed

# ---- help --------------------------------------------------------------------
help:
	@echo ""
	@echo "ZapTrap simulator -- Make targets"
	@echo "=================================="
	@echo ""
	@echo "  make setup              Install deps directly to host Python (FAST)"
	@echo "                          Uses pip install --user; no venv created."
	@echo "                          Reuses any packages already on host."
	@echo ""
	@echo "  make setup-venv         Opt-in: create .venv/ with --system-site-packages"
	@echo "                          Useful if you want isolation but want to reuse"
	@echo "                          host-installed numpy/scipy/matplotlib instead of"
	@echo "                          downloading them fresh."
	@echo ""
	@echo "  make list               List all available simulations with descriptions"
	@echo ""
	@echo "  make run NAME=<sim>     Run one simulation. Example:"
	@echo "                              make run NAME=loading-sweep"
	@echo "                          Outputs land in $(OUTPUT_DIR)/"
	@echo ""
	@echo "  make run-all            Run every simulation in sequence (~7 sec total)"
	@echo ""
	@echo "  make test               Run the pytest suite (smoke tests + calibration)"
	@echo ""
	@echo "  make docs               Open README.md"
	@echo ""
	@echo "  make clean              Remove generated outputs and __pycache__ dirs"
	@echo "  make clean-venv         Remove the virtual environment (if any)"
	@echo ""
	@echo "Quick start: make setup && make run-all"
	@echo ""

# ---- host setup: pip install --user, skipping anything already there ----
$(HOST_STAMP):
	@echo "[setup] installing zaptrap dependencies to host Python (user-site)"
	@echo "[setup] this is fast if numpy/scipy/matplotlib are already present"
	@echo ""
	@$(PIP_INSTALL) numpy scipy matplotlib pyyaml pandas pytest 2>/dev/null || \
		(echo "[setup] retrying with --break-system-packages (PEP 668 system)..." && \
		 $(PIP_INSTALL_FALLBACK) numpy scipy matplotlib pyyaml pandas pytest)
	@echo ""
	@echo "[setup] installing zaptrap package (editable)"
	@$(PIP_INSTALL) -e . 2>/dev/null || $(PIP_INSTALL_FALLBACK) -e .
	@touch $(HOST_STAMP)
	@echo ""
	@echo "[setup] done. Host Python is ready."
	@echo "[setup] run 'make list' to see available simulations."

setup: $(HOST_STAMP)

# ---- venv setup: inherits host site-packages so numpy etc. aren't re-downloaded ----
$(VENV_STAMP):
	@echo "[setup-venv] creating venv with --system-site-packages"
	@$(PYTHON) -m venv --system-site-packages $(VENV_DIR) 2>/dev/null || \
		$(PYTHON) -m venv --system-site-packages --copies $(VENV_DIR)
	@echo "[setup-venv] installing any missing packages into venv"
	@$(VENV_DIR)/bin/pip install --upgrade pip
	@$(VENV_DIR)/bin/pip install numpy scipy matplotlib pyyaml pandas pytest
	@echo "[setup-venv] installing zaptrap (editable)"
	@$(VENV_DIR)/bin/pip install -e .
	@touch $(VENV_STAMP)
	@echo ""
	@echo "[setup-venv] done. Venv at $(VENV_DIR)/"
	@echo "[setup-venv] run 'make list' to see available simulations."

setup-venv: $(VENV_STAMP)

# ---- guard: nag the user to run setup first ----
check-installed:
	@if [ ! -f $(HOST_STAMP) ] && [ ! -f $(VENV_STAMP) ]; then \
		echo ""; \
		echo "ERROR: zaptrap is not installed yet."; \
		echo ""; \
		echo "Run one of:"; \
		echo "    make setup           # install to host Python (default, fast)"; \
		echo "    make setup-venv      # opt-in venv with --system-site-packages"; \
		echo ""; \
		exit 2; \
	fi

# ---- list --------------------------------------------------------------------
list: check-installed
	@$(PYTHON_RUN) examples/run_all_demos.py --list

# ---- run individual simulation -----------------------------------------------
run: check-installed check-name
	@$(PYTHON_RUN) examples/run_all_demos.py --run $(NAME) --output $(OUTPUT_DIR)

check-name:
	@if [ -z "$(NAME)" ]; then \
		echo ""; \
		echo "ERROR: 'make run' requires NAME=<simulation>."; \
		echo ""; \
		echo "Example:"; \
		echo "    make run NAME=loading-sweep"; \
		echo ""; \
		echo "See available simulations with 'make list'."; \
		echo ""; \
		exit 2; \
	fi

# ---- run-all -----------------------------------------------------------------
run-all: check-installed
	@$(PYTHON_RUN) examples/run_all_demos.py --output $(OUTPUT_DIR)

# ---- test --------------------------------------------------------------------
test: check-installed
	@$(PYTHON_RUN) -m pytest tests/ -v

# ---- docs --------------------------------------------------------------------
docs:
	@if [ -f README.md ]; then \
		echo "Opening README.md in default viewer..."; \
		if command -v xdg-open >/dev/null 2>&1; then xdg-open README.md; \
		elif command -v open >/dev/null 2>&1; then open README.md; \
		else echo "Cannot auto-open. Read it at: $$(pwd)/README.md"; fi; \
	else \
		echo "README.md not found in $$(pwd)"; \
		exit 1; \
	fi

# ---- clean -------------------------------------------------------------------
clean:
	@echo "[clean] removing generated outputs (keeps $(OUTPUT_DIR)/graphs/*.py)"
	@rm -f $(OUTPUT_DIR)/*.csv $(OUTPUT_DIR)/*.png $(OUTPUT_DIR)/provenance.json
	@rm -f $(OUTPUT_DIR)/graphs/*.png
	@echo "[clean] removing __pycache__ directories"
	@find . -type d -name __pycache__ -not -path './$(VENV_DIR)/*' -exec rm -rf {} + 2>/dev/null || true
	@echo "[clean] removing pytest cache"
	@rm -rf .pytest_cache
	@echo "[clean] removing host install stamp (deps remain installed in user-site)"
	@rm -f $(HOST_STAMP)
	@echo "[clean] done"

clean-venv:
	@echo "[clean-venv] removing $(VENV_DIR)/"
	@rm -rf $(VENV_DIR)
	@echo "[clean-venv] done."
