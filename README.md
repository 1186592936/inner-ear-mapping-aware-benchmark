# inner-ear-mapping-aware-benchmark

Reproducible command-line report generator for mapping-aware single-cell foundation-model evaluation, validated in the inner ear and stress-tested in non-inner-ear heart and peripheral-blood datasets.

## Public benchmark repository

Public code and aggregate-result repository: <https://github.com/1186592936/inner-ear-mapping-aware-benchmark>

The repository contains analysis code, configuration, benchmark tables, checksums, reporting standards, R figure sources and aggregate figure exports. It excludes manuscript files, credentialed patient-level records and prediction caches.
The `figures_schematics/` directory contains the editable draw.io sources and rendered previews for the technical roadmap and graphical abstract.
The figure palette follows a reference-guided yellow–orange–wine–purple–cyan–green system; every figure label remains black or white.

## One-line report generation

From an installed environment:

```powershell
inner-ear-map-audit --root <analysis-root> --output <report-directory>
```

Install editable from the repository root with:

```powershell
python -m pip install -e .
```

The command writes:

- `audit_report.json`: machine-readable metadata, outcomes and warnings;
- `mapping_summary.csv`: mapping-resource and policy audit;
- `conventional_baseline_metrics.csv`: PCA/HVG, marker-score and KNN controls;
- `foundation_vs_baseline_paired.csv`: paired cell-level uncertainty intervals;
- `sample_level_exact_signflip_tests.csv`: sample-level paired robustness tests;
- `external_confounding_and_permutation_controls.csv`: within-condition label permutations and class-balanced fixed-prediction controls;
- `scanvi_primary_metrics.csv`: long-budget scANVI reference-mapping baseline;
- `controlled_mapping_intervention_summary.csv` and paired deltas: fixed-weight input-layer mapping and tokenization interventions;
- `independent_adult_utricle_external_transfer.csv`, `independent_adult_utricle_leave_sample.csv`: independent Luca/Dabdoub adult validation;
- `independent_fetal_vestibular_external_transfer.csv`: independent HIEDRA fetal vestibular validation;
- `reverse_crosslab_transfer.csv`: reverse Luca-to-GSE207817 transportability;
- `transportability_envelope.csv`: cross-domain ranking summary;
- `module_summary.csv`: biological module and biotype retention;
- `risk_summary.csv`: risk-score calibration results;
- `official_sample_metadata.csv` and `donor_proxy_cluster_registry.csv`: audited de-identified Luca/Dabdoub specimen attributes and operational donor proxies;
- `fixed_transfer_donor_cluster_bootstrap.csv` and `leave_one_donor_proxy_out_cluster_bootstrap.csv`: donor-cluster uncertainty and held-out biological-unit results;
- `matched_pretraining_ablation_summary.csv`, `matched_pretraining_paired_contrasts.csv`, `label_permutation_controls.csv` and `matched_pretraining_embedding_geometry_summary.csv`: complete three-arm matched miniature pretraining mechanism analysis;
- `cross_tissue_conventional_summary.csv`, `cross_tissue_foundation_summary.csv` and `cross_tissue_all_summary.csv`: matched random and grouped-holdout performance on Heart Cell Atlas and PBMC;
- `heart_gene_visibility_summary.csv`, `heart_visibility_groups.csv`, `heart_cell_visibility.csv.gz` and the corresponding PBMC tables: cross-tissue identifier, vocabulary and expression-weighted visibility audits;
- `cross_tissue_audit_manifest.json`: data scope, checksums, label counts, denominator constraints and selected-cell counts;
- `audit_report.md`: human-readable report.

## Inputs

The report generator reads frozen analysis tables under `work/wp1`, `work/wp6`, `work/wp4`, `work/wp3` and `work/wp9_cross_tissue`. Public Heart Cell Atlas and PBMC matrices can be retrieved with `scripts/wp9_download_cross_tissue.py`; frozen embeddings are generated with `scripts/wp9_cross_tissue_embed.py`. Dependencies are pinned in `pyproject.toml` and `environment-lock.txt`; model hashes are recorded in `model_hashes.csv`; figure source data are stored in `outputs/manuscript_figures/`, `outputs/manuscript_figures_extended/`, and `benchmark_tables/`. The associated scripts and benchmark-table manifest document the remaining steps.

## Output semantics

The tool reports mapping-resource-dependent visibility, supervised label-transfer performance and grouped-holdout transportability. It does not emit a universal “usable” or “unusable” decision. Cells are prediction units, samples or donors are biological units, and seeds are computational repeats. Fixed-weight input perturbations are interpreted as sensitivity to input construction. The separate matched three-arm miniature experiment is a mechanism-controlled pretraining ablation; it is not a causal decomposition of Geneformer or scGPT pretraining. PBMC uses a filtered 3,346-gene panel, while Heart Cell Atlas preserves a full transcriptome; these denominators are maintained separately.

## Data and third-party terms

Original software is MIT licensed. GEO/gEAR datasets and Geneformer/scGPT checkpoints remain under their original terms. Derived benchmark tables are provided with complete provenance and checksums.

## Archival release

Run `release/make_manifest.py` to regenerate SHA-256 manifests. The public repository is <https://github.com/1186592936/inner-ear-mapping-aware-benchmark>. The v0.1.1 release is archived at <https://doi.org/10.5281/zenodo.25696669>; the concept DOI <https://doi.org/10.5281/zenodo.25692986> resolves to the latest version. The earlier v0.1.0 record remains available at <https://doi.org/10.5281/zenodo.25692987> and is not silently overwritten.

## R figure reproduction

The publication figures are reproduced with:

```powershell
Rscript scripts/r_figures/run_all_r_figures.R all
```

The output includes editable SVG/PDF, 600-dpi TIFF, PNG previews and machine-readable QA reports. See `R_FIGURE_REPRODUCIBILITY.md` for the figure contract.

The cross-tissue Supplementary Figure S8 is reproduced with:

```powershell
Rscript scripts/r_figures/cross_tissue_figures.R
```
