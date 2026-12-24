# ADP-Homology-Aware-Evaluation

Code, frozen model configurations and results for the manuscript

> **Quantifying the Provenance-to-Function Gap in Antidiabetic Peptide Prediction:
> Homology-Aware Evaluation and the ADP-Hybrid Baseline**
> (preprint: bioRxiv, doi:10.64898/2026.09.25.754557)

The study re-evaluates the two-layer antidiabetic peptide (ADP) benchmark of ADP-Fuse
(Basith et al., *Computers in Biology and Medicine* 165:107386, 2023,
doi:10.1016/j.compbiomed.2023.107386) under homology-aware and length-controlled
protocols. Layer 1 separates ADPs from non-ADPs. Layer 2 separates type-1 from
type-2 associated ADPs.

## Contents

| Path | What it holds |
|---|---|
| `dataset/` | The four benchmark files distributed with ADP-Fuse, unchanged |
| `scripts/` | Analysis scripts, numbered in execution order, and four shared modules (`common.py`, `descriptors.py`, `models.py`, `stats.py`) |
| `artifacts/` | Frozen configurations (`*.json`) and the Optuna study databases of the searches (`*.db`) |
| `results/` | The results files the manuscript reports from (CSV and JSON) |
| `requirements.txt` | The package versions the results were produced with |

## Data

`dataset/Training/` and `dataset/Independent_Testing/` are the files distributed by
Basith et al. and are included unchanged, so that the partitioning and the evaluation
can be re-run as released. Please cite the ADP-Fuse article when using them.

| File | Positive | Negative |
|---|---:|---:|
| `Training/Layer1_training.txt` | 658 | 658 |
| `Training/Layer2_training.txt` | 500 | 200 |
| `Independent_Testing/L1_Ind.txt` | 219 | 741 |
| `Independent_Testing/L2_Ind.txt` | 155 | 22 |

Precursor sequences (`artifacts/precursor_sequences.json`) were retrieved from UniProt.

## Environment

Python 3.11.15 on macOS (Apple silicon). Neural models were trained on the Metal
Performance Shaders backend. Random seeds are fixed in every script.

```bash
python -m pip install -r requirements.txt
```

The ESM-2 checkpoints `esm2_t33_650M_UR50D` and `esm2_t30_150M_UR50D` are loaded
through `fair-esm`, which fetches them into the torch hub cache on first use.

## Model names

The manuscript and the files use these names.

| Name in the manuscript | Name in the results files | Configuration |
|---|---|---|
| Locked classical model | `Selected classical (ALL_noLen)` | `artifacts/locked_config.json`, written by `19_select_and_lock.py` before the independent files were scored |
| ADP-Hybrid | `ADP-Hybrid [matched-protocol]` | `artifacts/hybrid_best_random.json`: the 60-trial search with random folds as the objective (`27b_tune_hybrid_matched.py`) |
| ADP-Hybrid, cluster-fold arm | `ADP-Hybrid [homology-aware]` | `artifacts/hybrid_best.json`: the same search with 70%-identity cluster folds as the objective (`27_tune_hybrid.py`) |
| Neural model | `Proposed (this work)` | `artifacts/hpo_best.json` (`15_hpo.py`) |

Both arms of ADP-Hybrid were tuned after the first evaluation and scored at the second.

## The two evaluations of the independent files

The independent files were scored twice, and both evaluations are reported.

1. **First evaluation** (`20a`, `20b`, `20c`): the configuration locked by
   `19_select_and_lock.py`, the pre-specified comparators and the controls.
   Output: `results/locked_test_results.csv`. Every conclusion of the manuscript
   rests on this evaluation.
2. **Second evaluation** (`28_lock_and_test_v2.py`): both arms of ADP-Hybrid.
   Output: `results/locked_test_v2_results.csv`. It carries an optimistic bias of
   unknown magnitude, because the search that produced ADP-Hybrid was run after the
   first evaluation had been seen.

The first evaluation was itself re-run once, after an implementation error in the
length residualiser was corrected. The superseded output is kept in
`results/superseded/`.

`results/review_locked_evaluation.csv` (written by `49_review_tables.py`) puts both
evaluations in one table. MCC at the 0.5 threshold, with 95% bootstrap intervals:

| Layer | Model | Evaluation | MCC | 95% CI | Published ADP-Fuse MCC |
|---|---|:-:|---:|---|---:|
| 1 | Locked classical model | 1 | 0.764 | 0.721 to 0.803 | 0.841 |
| 1 | Comparator: all descriptors, LightGBM, fixed hyperparameters | 1 | 0.812 | 0.772 to 0.848 | 0.841 |
| 1 | Neural model | 1 | 0.736 | 0.689 to 0.782 | 0.841 |
| 1 | Length only | 1 | 0.619 | 0.570 to 0.667 | 0.841 |
| 1 | ADP-Hybrid | 2 | 0.808 | 0.771 to 0.845 | 0.841 |
| 1 | ADP-Hybrid, cluster-fold arm | 2 | 0.816 | 0.780 to 0.852 | 0.841 |
| 2 | Locked classical model | 1 | 0.831 | 0.701 to 0.947 | 0.858 |
| 2 | Comparator: all descriptors, LightGBM, fixed hyperparameters | 1 | 0.781 | 0.644 to 0.908 | 0.858 |
| 2 | Neural model | 1 | 0.751 | 0.601 to 0.893 | 0.858 |
| 2 | Length only | 1 | 0.633 | 0.443 to 0.808 | 0.858 |
| 2 | ADP-Hybrid | 2 | 0.745 | 0.602 to 0.880 | 0.858 |
| 2 | ADP-Hybrid, cluster-fold arm | 2 | 0.763 | 0.618 to 0.896 | 0.858 |

The layer-2 independent file has 22 negatives, so its intervals are wide and no
comparison on it is conclusive. ADP-Fuse itself was not re-run on these partitions;
the last column is the figure its authors published.

**Re-running `20a`, `20b`, `20c` or `28` is a further read of the independent files.**
The per-peptide predictions of the first evaluation are released
(`results/per_peptide_predictions_layer1.csv`, 960 rows, and `_layer2.csv`, 177 rows)
so that a new method can be compared by a paired test without scoring those files
again with this pipeline.

## Running order

Run from the repository root, for example `python scripts/01_dataset_audit.py`.

| Step | Scripts | Writes |
|---|---|---|
| Dataset audit | `01`, `02`, `03`, `04`, `05`, `06`, `07` | `results/audit/*.json` |
| Benchmark construction | `10_build_benchmark.py` | `artifacts/benchmark.pkl`: clusters, cluster-disjoint folds, length-matched pairs |
| Cross-validated baselines | `11`, `12`, `13` | `results/baselines_classical.csv`, ESM-2 embeddings, `results/deep_models.csv` |
| Neural search, ablation, length control | `15`, `16`, `17` | `artifacts/hpo_best.json`, `results/ablation.csv`, `results/length_matched_control.csv` |
| Selection and lock | `19_select_and_lock.py` | `results/all_cv_results.csv`, `artifacts/locked_config.json` |
| First evaluation | `20a`, `20b`, `20c` | `results/locked_test_results.csv` |
| Interpretability, robustness | `21`, `22` | `results/interpretability.json`, `results/robustness.csv`, `results/error_cases.csv` |
| Figures | `23`, `43` | `results/figures/`; `43` also writes the per-peptide predictions and `results/fragment_families.csv` |
| Integrity check | `26_integrity_check.py` | `results/integrity_check.json` |
| ADP-Hybrid search | `27`, `27b` (run `27b` with `HYBRID_OBJECTIVE=random`) | `artifacts/hybrid_best.json`, `artifacts/hybrid_best_random.json` |
| Second evaluation | `28_lock_and_test_v2.py` | `results/locked_test_v2_results.csv` |
| Efficiency benchmark | `29_efficiency_benchmark.py` | `results/efficiency_benchmark.csv` |
| Expanded search | `30`, `33`, `34`, `35`, `36`, `38` | `artifacts/hybrid_ensemble_random.json`, `artifacts/shap_interactions.json`, `artifacts/phase*.json`, `results/phase*.csv` |
| ADP-Fuse design rebuilt, under random and cluster folds | `44_adpfuse_repro_cv.py` | `results/adpfuse_repro_cv.csv` |
| Precursor attribution | `45`, `46` | `results/attribution_coverage.csv`, `results/audit/parent_proteins.json` |
| Audit of further benchmarks | `47_multi_benchmark_audit.py` | its recorded output is in `results/multi_benchmark/`; it needs the public datasets it audits, which are not included here |
| Nested cross-validation | `48a`, `48_run_nested.sh` (runs `48_nested_cv.py`) | `results/nested_cv.csv`, `results/nested_cv_oof.csv`, `results/nested_cv_summary.json` |
| Consolidated evaluation table | `49_review_tables.py` | `results/review_locked_evaluation.csv` |

The nested cross-validation uses training peptides only: the 60-trial search is
repeated inside each of ten outer folds.

## Which file supports which claim

This mirrors Supplementary Table S32.

| Claim | File |
|---|---|
| Homology clusters, cluster-disjoint folds, length-matched pairs | `scripts/10_build_benchmark.py` |
| Precursor attribution: 218 attributions across five precursors, nine negative controls | `scripts/46_parent_attribution.py`, `results/audit/parent_proteins.json` |
| Cross-validation: every descriptor, classifier and partition cell | `results/all_cv_results.csv` |
| Component ablation | `results/ablation.csv` |
| Length-matched control | `results/length_matched_control.csv` |
| Frozen configurations | `artifacts/locked_config.json`, `artifacts/hybrid_best.json`, `artifacts/hybrid_best_random.json` |
| Both evaluations, bootstrap intervals, homology strata | `results/locked_test_results.csv`, `results/locked_test_v2_results.csv` |
| Per-peptide predictions of the first evaluation | `results/per_peptide_predictions_layer1.csv`, `results/per_peptide_predictions_layer2.csv` |
| Efficiency | `results/efficiency_benchmark.csv` |
| Nested cross-validation | `scripts/48_nested_cv.py`, `results/nested_cv.csv` |
| Integrity check | `scripts/26_integrity_check.py`, `results/integrity_check.json` |

## What is not distributed

- **Regenerable caches.** The clustered benchmark object (`artifacts/benchmark.pkl`),
  the ESM-2 embeddings, the stored test predictions and the trained weights are
  written by the scripts and are not committed. Rebuilding the benchmark object is
  deterministic under the fixed seeds.
- **Figures.** `23_figures.py` and `43_paper_figures.py` write them to
  `results/figures/`.
- **Run logs.**

`results/integrity_check.json` is the output recorded on the machine the study was
run on. Two of the checker's tests cannot be repeated from a fresh clone: the
lock-ordering test compares file modification times, and the scored-once test reads
the run logs. The recorded output predates scripts `43`, `45` and `46`; these read
the independent files for figures and for precursor attribution only, fit nothing,
and are on the checker's allow-list in this release.

Two superseded outputs are kept for the record:
`results/superseded/locked_test_results_BUGGY_residualiser.csv` and
`results/phase3_imbalance_BUGGY_focal_sign.csv`. The corrected outputs are
`results/locked_test_results.csv` and `results/phase3_imbalance.csv`.

## Citation

If you use this code or these results, please cite the manuscript above and the
ADP-Fuse article whose benchmark it evaluates.

## License

The code and the results files in this repository are released under the MIT
License (see `LICENSE`). The four benchmark files in `dataset/` are distributed by
the authors of ADP-Fuse and are included unchanged; the license does not cover
them. The precursor sequences in `artifacts/precursor_sequences.json` come from
UniProt (CC BY 4.0).
