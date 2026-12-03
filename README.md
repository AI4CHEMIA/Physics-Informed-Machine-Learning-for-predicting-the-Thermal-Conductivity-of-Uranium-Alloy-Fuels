# Physics-informed machine learning for predicting the thermal conductivity of uranium alloy fuels

Code, data and manuscript source for

> *Physics-Informed Machine Learning Turns Electron Physics into Transferable Thermal Conductivity Predictions for Uranium Alloy Fuels* by Abdulelah S. Alshehri, Zhihong Yuan and Salim Mokraoui (prepared for the
> Journal of Nuclear Materials), with its Supplementary data.

The study uses the 801-record compilation of Lu et al., *J. Nucl. Mater.* 583 (2023) 154553
(doi:10.1016/j.jnucmat.2023.154553), the previous machine-learning study of these alloys. Learners are built on a
physics prior (Wiedemann–Franz law, Nordheim–Redlich–Kister disorder scattering, resistivity saturation), learn its
residual and know whether each record was measured or calculated. They are benchmarked against the learners of Lu et
al. re-trained on identical data and splits, tested on alloys withheld from training, compared with the same
learners without the prior and with a model-free noise floor of the data, and interpreted in physical units.
Before modeling, every record was screened against physical and chemical constraints (consistency filtering);
126 of the 801 records with suspected inconsistencies were relabeled, corrected or removed, which gives the
795-record filtered dataset `data/data_filtered.csv` (change log with evidence: `results/audit_log.csv`).

## Main results (regenerated from `results/` by `make paper`)

Every accuracy below is a **test** error: on records held out from training (known alloys) or on alloys withheld
entirely from training (unseen alloys). MAPE is the mean absolute percentage error on the same test records.

| RMSE (W m⁻¹ K⁻¹) | known alloys (10 random 70/30 splits) | unseen alloys (whole alloy withheld) |
|---|---|---|
| MLP / RFR as reported by Lu et al. (original dataset, one split) | 8.3 / 10.2 | – |
| black-box learners re-trained on the filtered dataset: MLP / RFR / XGB | 3.63 / 2.46 / 1.91 | 10.1 / 14.5 / 14.7 |
| fidelity-aware Gaussian process without the physics prior (control, GP-F, no prior) | 0.89 | 24.6 |
| physics prior alone (closed form, PB-np) | 3.40 | 4.41 |
| **GP on the physics prior, fidelity-aware, heteroscedastic noise (GP-FH)** | **0.78 ± 0.08** (MAPE 1.5 %) | 4.75 |
| **physics-informed ensemble (ENS-F)** | 1.00 | **4.14** (MAPE 7.5 %) |
| model-free noise floor of the test records | 0.33–0.58 | |

* Known alloys: the test RMSE, MAE and MAPE of GP-FH are 68 %, 75 % and 73 % below those of the best published
  learner (RFR) re-trained on the same data; on measured records its error (0.64) equals the noise floor of those
  records (0.63), so this benchmark is saturated. Adding the fidelity information to the GP on the prior lowers the
  test RMSE by 38 % (p = 0.016).
* Unseen alloys: adding the physics prior lowers the test RMSE of the same GP by 81 % (p < 0.001), and ENS-F has a
  59 %, 48 % and 40 % lower RMSE, MAE and MAPE than the better published learner (MLP).
* Unseen alloys: the prior is what keeps the error low (4.1–4.8 against 10–25 W m⁻¹ K⁻¹); for U-rich alloys the
  black-box and physics-informed learners reach about 1.9–3.0 W m⁻¹ K⁻¹.
* Alloying rules (γ phase, 1073–1273 K, up to 20 at.%): each at.% of Zr, Mo or Pu lowers k by about 0.9 %, each
  at.% of Nb by about 0.7 %, as the records also show; Mo acts through disorder scattering, Zr through its own
  resistivity.

## Layout

```
data/         raw_dataset_gbk.csv   the compilation of Lu et al. (2023), unchanged (GBK-encoded CSV)
              data_raw.csv          the same records, parsed (written by scripts/audit.py)
              data_filtered.csv     the filtered dataset (written by scripts/audit.py; named data_curated.csv in
                                    the logs of earlier runs)
              SHA256SUMS            checksums of the three files
src/          library: descriptors (features.py), physics prior (physics.py), learners (models.py), physics-informed
              neural network in JAX (pinn.py), noise estimators (noise.py), evaluation (evalcore.py), stored
              predictions (predstore.py)
scripts/      pipeline steps; each reads data/ and results/ and writes results/ (see below)
results/      stored predictions (preds_*.pkl), fitted final models and every derived table (CSV/JSON)
figures/      Figure_1 ... Figure_6 (article), Figure_S1 ... Figure_S10 (supplement), graphical abstract;
              vector PDF + 600-dpi PNG
manuscript/   main.tex + sections/ (article), supplementary.tex, references.bib, highlights.txt,
              generated/ (tables and number macros written by scripts/make_tables.py),
              submission/ (single-file sources, PDFs and artwork for upload, written by scripts/make_submission.py)
tests/        unit tests of the physics prior, the noise estimators, the descriptors and a model smoke test
logs/         logs of the runs that produced results/, with timings; reproduction_check.md
```

## Reproducing

```bash
python -m pip install -r requirements.txt     # pinned versions (Python 3.13)
make test        # unit tests (~5 s)
make paper       # tables, figures, article and supplement from the stored results (~1 min; needs TeX)
make verify      # data checksums, headline numbers, a model re-fit, manuscript consistency (~5 s)
make submission  # single-file sources + artwork in manuscript/submission/
make reproduce   # everything from data/raw_dataset_gbk.csv (~4 h on 2 CPU cores)
```

`./run_all.sh` (full pipeline) and `./run_all.sh --paper` do the same without make. `make reproduce` first moves the
current `results/` to `results.previous/`; the evaluation scripts otherwise resume from cached predictions.

### Pipeline (in order)

| Step | Script | Writes | Time* |
|---|---|---|---|
| consistency filtering (audit) | `audit.py` | `data/data_*.csv`, `results/audit_*` | 4 s |
| first round: random splits, leave-alloy-out, original dataset, validation points | `run_eval.py P1` … `P4` | `results/preds_P*.pkl` | 15 / 52 / 6 / 2 min |
| first-round tables | `analyze.py` | `results/table_P*.csv` | < 1 min |
| second round (fidelity input, noise model, stacking) | `optimize.py P1`, `P2` | `results/preds_opt_P*.pkl` | 25 / 67 min |
| control experiments without the prior | `ablation.py P1`, `P2`, `table` | `results/preds_ablation_*.pkl`, `table_ablation.csv` | 1.5 / 15 min |
| conformal intervals | `uq.py` | `results/uq_summary.json` | < 1 s |
| interpretation | `explain.py`, `explain_finish.py` | `results/final_models.pkl`, `results/xai_*` | 5 min |
| noise floor | `floor.py` | `results/floor_*` | 9 s |
| second-round tables | `analyze_opt.py P2` | `results/table_opt_*`, `opt_summary.json` | < 1 min |
| interpolation oracle | `oracle.py` | `results/oracle_P1.*` | < 1 min |
| physics-consistency audit | `physcheck.py`, `physcheck.py opt` | `results/physics_consistency*` | 2.5 / 3 min |
| γ-field maps and dilute-limit costs | `design.py` | `results/design_*` | < 1 min |
| solute costs, secant 0–20 at.%, model and records | `solute_costs.py` | `results/solute_costs*.csv` | < 1 s |
| bcc classification | `classify.py` | `results/table_classification.csv` | 4 min |
| learning curves | `learning_curves.py` | `results/learning_curves.*` | 11 min |
| electronic share of k in the fitted prior | `electron_fraction.py` | `results/electron_fraction.json` | 1 s |
| errors by alloy system, Kim et al. and Zhou et al. benchmarks | `literature_benchmarks.py` | `results/p2_by_system.csv`, `results/literature_benchmarks.json` | 10 s |
| tables, number macros, highlights | `make_tables.py` | `manuscript/generated/`, `manuscript/highlights.txt` | < 1 min |
| figures | `figures_main.py`, `figures.py` | `figures/` | < 1 min |
| verification | `verify_results.py` | — | 5 s |

\* wall time on 2 CPU cores, from `logs/`.


## Determinism

All splits, learners and bootstraps use fixed seeds, and the evaluation scripts pin BLAS/XLA to one thread per
process. `verify_results.py` re-trains the phase-free physics prior and GP-FH on split 0 of the random splits and
requires their test predictions to equal the stored ones. All other steps except the two long evaluation runs were
re-run in a clean copy of the repository and reproduced every stored output byte for byte
(`logs/reproduction_check.md`). On a different CPU or library version the GP optimizer can stop at a slightly
different optimum; differences then appear in the third significant digit of individual predictions.

## Data

`data/raw_dataset_gbk.csv` is the compilation published with Lu et al. (2023) and is redistributed unchanged for
reproducibility; its terms of use are those of the original publication. All corrections of suspected
inconsistencies are applied by `scripts/audit.py` and listed record by record in `results/audit_log.csv`; because
they rest on physical inference rather than on the original laboratory records, every decision can be revisited
there.
