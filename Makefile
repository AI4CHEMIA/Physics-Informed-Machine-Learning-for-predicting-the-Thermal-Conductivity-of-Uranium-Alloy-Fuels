# Reproduces every number, table and figure of the manuscript.
#
#   make paper       tables, figures, article and supplement from stored results  (~1 min)
#   make verify      checks of data, stored results, manuscript numbers, re-fit    (~15 s)
#   make test        unit tests                                                    (~5 s)
#   make submission  flattened single-file LaTeX source + artwork for the journal
#   make reproduce   full pipeline from data/raw_dataset_gbk.csv                  (~4 h on 2 CPU cores)
#                    the current results/ are first moved to results.previous/
#
# Steps run in the order listed; do not use make -j.
PY    ?= python
SHELL := /bin/bash

.PHONY: all paper tables figures pdf verify verify-quick test submission reproduce clean-results \
        audit eval analysis optimize ablation uq xai floor analysis-opt oracle physcheck design costs classify \
        curves electrons clean

all: paper verify

paper: tables figures pdf

tables:
	$(PY) scripts/literature_benchmarks.py > /dev/null
	$(PY) scripts/make_tables.py

figures:
	$(PY) scripts/figures_main.py
	$(PY) scripts/figures.py

pdf:
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet main.tex supplementary.tex

verify:
	$(PY) scripts/verify_results.py

verify-quick:
	$(PY) scripts/verify_results.py --quick

test:
	$(PY) -m pytest -q tests

submission: pdf
	$(PY) scripts/make_submission.py

# ---------------------------------------------------------------- full pipeline (raw data -> paper)
reproduce: clean-results audit eval analysis optimize ablation uq xai floor analysis-opt oracle physcheck design \
           costs classify curves electrons paper verify

clean-results:
	rm -rf results.previous && mv results results.previous && mkdir -p results logs

audit:             # physics-guided audit: data/raw_dataset_gbk.csv -> data/data_raw.csv, data/data_filtered.csv
	$(PY) scripts/audit.py | tee logs/audit.log

eval:              # first round: P1 (10 random splits), P2 (leave-alloy-out), P3 (raw labels), P4 (Lu et al. points)
	for p in P1 P2 P3 P4; do $(PY) scripts/run_eval.py $$p | tee logs/$$p.log; done

analysis:
	$(PY) scripts/analyze.py > results/analysis_printout.txt

optimize:          # second round: fidelity input, plug-in noise, Matern-3/2, nested stacking
	$(PY) scripts/optimize.py P1 | tee logs/opt_P1.log
	$(PY) scripts/optimize.py P2 | tee logs/opt_P2.log

ablation:          # control experiments without the physics prior (GP-F, no prior; GP, no prior; XGB-F)
	$(PY) scripts/ablation.py P1 | tee logs/ablation_P1.log
	$(PY) scripts/ablation.py P2 | tee logs/ablation_P2.log
	$(PY) scripts/ablation.py table

uq:
	$(PY) scripts/uq.py | tee logs/uq.log

xai:               # final models on all data, Shapley values, ALE, bootstrapped prior, distillation, budget
	$(PY) scripts/explain.py | tee logs/explain.log
	$(PY) scripts/explain_finish.py | tee logs/explain_finish.log

floor:             # model-free noise floor
	$(PY) scripts/floor.py | tee logs/floor.log

analysis-opt:
	$(PY) scripts/analyze_opt.py P2 | tee logs/analyze_opt.log

oracle:
	$(PY) scripts/oracle.py | tee logs/oracle.log

physcheck:         # label-free physics-consistency audit on a design grid
	$(PY) scripts/physcheck.py | tee logs/physcheck.log
	$(PY) scripts/physcheck.py opt | tee logs/physcheck_opt.log

design:
	$(PY) scripts/design.py | tee logs/design.log

costs:             # conductivity cost of each solute (secant 0-20 at.%), model and records
	$(PY) scripts/solute_costs.py | tee logs/solute_costs.log

classify:          # bcc-phase classification (first stage of Lu et al.)
	$(PY) scripts/classify.py | tee logs/classify.log

curves:            # learning curves and their asymptotes
	$(PY) scripts/learning_curves.py | tee logs/learning_curves.log

electrons:         # electronic share of k in the fitted physics prior (Fig. 1, abstract, Section 3.1)
	$(PY) scripts/electron_fraction.py | tee logs/electron_fraction.log

clean:
	cd manuscript && latexmk -c -quiet main.tex supplementary.tex; rm -rf scripts/__pycache__ src/__pycache__ tests/__pycache__ .pytest_cache
