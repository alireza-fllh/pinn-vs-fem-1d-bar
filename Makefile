.PHONY: help setup example inrange extrap hero anim sweep reproduce format test test-all clean

# --------- User knobs (override at CLI: make inrange CFG=examples/xyz.yaml) ----------
PY      ?= python
CFG     ?= examples/tip_load_inrange.yaml
EXAMPLES = $(wildcard examples/*.yaml)
OUT      = data/outputs

# --------- Help ----------
help:
	@echo "Targets:"
	@echo "  make example CFG=examples/<file>.yaml   # run any YAML example"
	@echo "  make inrange                            # tip load, P=0.60 (uses examples/tip_load_inrange.yaml)"
	@echo "  make extrap                             # tip load, P=1.20 (uses examples/tip_load_extrapolate.yaml)"
	@echo "  make hero RUNS=\"<dir> [<dir>]\" CASE=<case> [METRICS=<metrics.csv>]  # hero figure"
	@echo "  make anim RUN=<dir> CASE=<case> [STRIDE=k]                  # training GIF"
	@echo "  make sweep                              # sweep + plot (data/outputs/sweep/)"
	@echo "  make reproduce                          # everything + banners/ (~30 min on CPU)"
	@echo "  make test                               # fast tests (what CI runs)"
	@echo "  make test-all                           # also slow training tests"
	@echo "  make setup | format | clean             # dev utilities"

# --------- Install project in editable mode ----------
setup:
	$(PY) -m pip install -e .

# --------- Run from YAML (recommended path) ----------
example:
	$(PY) -m src.experiments.run_from_config --cfg $(CFG)

inrange:
	$(MAKE) example CFG=examples/tip_load_inrange.yaml

extrap:
	$(MAKE) example CFG=examples/tip_load_extrapolate.yaml

# --------- Hero figure for existing run dirs (one prediction panel per dir) ----------
# Usage:
#   make hero RUNS="data/outputs/examples/tip_inrange data/outputs/examples/tip_extrap" CASE=tip_load
hero:
	@if [ -z "$(RUNS)" ] || [ -z "$(CASE)" ]; then \
		echo "Usage: make hero RUNS=\"<dir> [<dir>]\" CASE=<case> [METRICS=<metrics.csv>]"; exit 2; \
	fi
	$(PY) -m src.visualization.hero_figure --run $(RUNS) --case $(CASE) \
	  $(if $(METRICS),--metrics-csv $(METRICS))

# --------- Training animation for one run dir (every STRIDE-th snapshot epoch) ----------
anim:
	@if [ -z "$(RUN)" ] || [ -z "$(CASE)" ]; then \
		echo "Usage: make anim RUN=<dir> CASE=<case> [STRIDE=k]"; exit 2; \
	fi
	$(PY) -m src.visualization.animate_joint --run $(RUN) --case $(CASE) --stride $(or $(STRIDE),1)

# --------- Data-efficiency / noise sweep (~25 min on CPU) ----------
sweep:
	$(PY) -m src.experiments.sweep_metrics --out $(OUT)/sweep
	$(PY) -m src.visualization.plot_metrics --csv $(OUT)/sweep/metrics.csv

# --------- All examples, the sweep, and the README figures in banners/ ----------
# Run from a clean tree: environment.txt records the commit (+ "-dirty"), taken before anything
# is written (the run itself overwrites the tracked banners).
reproduce:
	commit=$$(git describe --always --dirty); \
	{ echo "commit   $$commit"; echo "date     $$(date -u +%F)"; echo "platform $$(uname -sm)"; \
	  $(PY) --version; \
	  $(PY) -m pip list --format=freeze 2>/dev/null | grep -iE '^(numpy|torch|matplotlib|pyyaml)=='; \
	} > banners/environment.txt
	for cfg in $(EXAMPLES); do $(MAKE) example CFG=$$cfg || exit 1; done
	$(MAKE) sweep
	$(PY) -m src.visualization.plot_metrics --csv $(OUT)/sweep/metrics.csv --out banners
	$(PY) -m src.visualization.hero_figure --case tip_load \
	  --run $(OUT)/examples/tip_inrange $(OUT)/examples/tip_extrap \
	  --models pinn hybrid bb --metrics-csv $(OUT)/sweep/metrics.csv --out banners/hero_full
	$(PY) -m src.visualization.animate_joint --case tip_load --run $(OUT)/examples/tip_extrap \
	  --stride 5 --out banners/anim_joint_extrap

# --------- Dev utilities ----------
format:
	black src tests

test:
	$(PY) -m pytest -q

test-all:
	$(PY) -m pytest -q --runslow

clean:
	rm -rf data/outputs/*/*.png data/outputs/*/*.svg
