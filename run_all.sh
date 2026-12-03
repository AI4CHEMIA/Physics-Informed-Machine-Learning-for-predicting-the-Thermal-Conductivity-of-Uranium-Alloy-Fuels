#!/usr/bin/env bash
# Full pipeline without make: raw data -> results -> tables -> figures -> PDF -> verification.
# Usage:  ./run_all.sh            full pipeline (~4 h on 2 CPU cores; current results/ moved to results.previous/)
#         ./run_all.sh --paper    tables, figures and PDF from the stored results (~1 min)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p logs
step() { echo "== $*"; local t=$(date +%s); "$@"; echo "   ($(( $(date +%s) - t )) s)"; }

if [[ "${1:-}" != "--paper" ]]; then
  rm -rf results.previous; [[ -d results ]] && mv results results.previous; mkdir -p results
  step $PY scripts/audit.py                          | tee logs/audit.log
  for p in P1 P2 P3 P4; do step $PY scripts/run_eval.py $p | tee logs/$p.log; done
  step $PY scripts/analyze.py > results/analysis_printout.txt
  step $PY scripts/optimize.py P1                    | tee logs/opt_P1.log
  step $PY scripts/optimize.py P2                    | tee logs/opt_P2.log
  step $PY scripts/ablation.py P1                   | tee logs/ablation_P1.log
  step $PY scripts/ablation.py P2                   | tee logs/ablation_P2.log
  step $PY scripts/ablation.py table
  step $PY scripts/uq.py                             | tee logs/uq.log
  step $PY scripts/explain.py                        | tee logs/explain.log
  step $PY scripts/explain_finish.py                 | tee logs/explain_finish.log
  step $PY scripts/floor.py                          | tee logs/floor.log
  step $PY scripts/analyze_opt.py P2                 | tee logs/analyze_opt.log
  step $PY scripts/oracle.py                         | tee logs/oracle.log
  step $PY scripts/physcheck.py                      | tee logs/physcheck.log
  step $PY scripts/physcheck.py opt                  | tee logs/physcheck_opt.log
  step $PY scripts/design.py                         | tee logs/design.log
  step $PY scripts/solute_costs.py                   | tee logs/solute_costs.log
  step $PY scripts/classify.py                       | tee logs/classify.log
  step $PY scripts/learning_curves.py                | tee logs/learning_curves.log
  step $PY scripts/electron_fraction.py              | tee logs/electron_fraction.log
fi
step $PY scripts/literature_benchmarks.py > /dev/null
step $PY scripts/make_tables.py
step $PY scripts/figures_main.py
step $PY scripts/figures.py
(cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet main.tex supplementary.tex)
step $PY scripts/verify_results.py
