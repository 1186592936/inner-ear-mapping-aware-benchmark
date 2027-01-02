# inner-ear-mapping-aware-benchmark

MAFM-Audit: a reproducible command-line method and schema-validated reporting standard for mapping-aware single-cell foundation-model evaluation. The framework is validated in the inner ear and stress-tested in non-inner-ear heart and peripheral-blood datasets.

## Public benchmark repository

Public code and aggregate-result repository: <https://github.com/1186592936/inner-ear-mapping-aware-benchmark>

The repository contains analysis code, configuration, benchmark tables, checksums, reporting standards, R figure sources and aggregate figure exports. It excludes manuscript files, credentialed patient-level records and prediction caches.
The `figures_schematics/` directory contains the editable draw.io sources and rendered previews for the technical roadmap and graphical abstract.
The figure palette follows a reference-guided yellow–orange–wine–purple–cyan–green system; every figure label remains black or white.

## v0.5.0 benchmark extension: independent-family external validation

Version-specific archive DOI: <https://doi.org/10.5281/zenodo.25903817>.

The 2027-01-03 benchmark extension adds source-trained external validation
for UCE 4-layer, scFoundation and frozen scBERT on two author-labelled human
vestibular cohorts. HIEDRA contributes 2,692 fetal vestibular Hair and
Supporting cells. Luca contributes 5,291 adult utricle integer-UMI cells
reconciled to three deposited specimens and operational donor proxies.
Source classifiers use identical labels, features and split logic across
model families. Target labels remain unused for source transfer. Luca
leave-one-donor-proxy-out target fits are reported separately as sensitivity
analyses.

| Model | HIEDRA BA (%) | HIEDRA Hair recall (%) | Luca source BA (%) | Luca Hair recall (%) | Luca donor-proxy fit BA (%) |
|---|---:|---:|---:|---:|---:|
| UCE 4-layer | 91.24 | 82.75 | 74.37 | 48.84 | 78.00 |
| scFoundation | 87.43 | 74.86 | 75.40 | 51.16 | 81.84 |
| scBERT frozen mean-plus-CLS | 56.01 | 99.63 | 60.98 | 38.37 | 59.39 |

The frozen scBERT result characterizes the declared mean-plus-CLS readout
with the community checkpoint mirror. HIEDRA inputs are count-like
expm1 back-transforms of stored normalized values; Luca inputs are integer
raw UMIs. A separate Python 3.12.16 / scikit-learn 1.10.0 environment exactly
reproduced all six source-transfer rows and all three Luca donor-proxy
summaries, with maximum absolute difference 0.0. Aggregate results are in
`benchmark_tables/independent_family_external_validation_metrics.csv`,
`benchmark_tables/independent_family_external_validation_luca_donor_proxy.csv`
and `benchmark_tables/external_independent_environment_recompute.json`.
Scripts are under `scripts/wp11_*`.

## v0.4.0 benchmark extension: independent families and third tissue

The 2027-01-02 benchmark extension adds three independent model families on
the same 1,677 GSE207817 raw-UMI human utricle cells:

- version-specific archive DOI: <https://doi.org/10.5281/zenodo.25893964>;
- concept DOI: <https://doi.org/10.5281/zenodo.25692986>;

- scFoundation official public checkpoint (`genbio-ai/scFoundation`);
- scBERT byte-identical community checkpoint with documented upstream
  authentication boundary;
- UCE 4-layer official assets mirrored by Helical, with official byte sizes.

Eight frozen checkpoints now span five model families: Geneformer, scGPT,
scFoundation, scBERT and UCE. A third complete raw-count transcriptome is
provided by 8,444 CELLxGENE human liver cells and 32,088 genes from five
donors. Six author-defined broad classes enter a donor-balanced 600-cell
benchmark.

The extension adds scripts, hashes, checkpoint provenance, exact-split
metrics, paired cell-bootstrap tables, visibility summaries and Figure 7
source data under `scripts/wp11_*`,
`work/wp11_independent_models/` and `outputs/wp11_figures/`. Independent
clean-environment recomputation exactly reproduced all four GSE207817
metrics and both liver metrics for scFoundation and UCE.

Key frozen-transfer results on GSE207817 raw UMIs are:

| Model | Random BA (%) | Leave-sample BA (%) |
|---|---:|---:|
| Geneformer-V2-104M | 89.09 | 87.21 |
| scGPT whole-human | 82.01 | 77.66 |
| scFoundation | 93.24 | 89.27 |
| scBERT frozen encoding | 64.18 | 60.37 |
| UCE 4-layer | 85.44 | 83.05 |
| HVG-logistic | 94.30 | 93.31 |
| scANVI | 94.46 | 91.89 |

On human liver, scFoundation reached 94.33%/90.67% under
random/leave-donor evaluation; UCE reached 94.17%/90.33%. These values
bounded the independent-family gains by strong conventional baselines and
kept the manuscript's audit-standard positioning.

## One-line report generation

Run the bundled, deterministic standard test set after installation:

```powershell
mafm-audit demo --output report-demo
```

The command materializes the versioned synthetic inputs under
`report-demo/_demo_input`, writes JSON, CSV, Markdown and SHA-256 outputs, and
exits non-zero if any required evidence is absent. It does not download or
redistribute patient data or model weights.

For a completed analysis root:

```powershell
mafm-audit --root <analysis-root> --output <report-directory> --strict
```

`inner-ear-map-audit` remains available as a backward-compatible entry point. Install the development environment with:

```powershell
python -m pip install -e ".[test]"
```

The command writes:

- `audit_report.json`: schema-validated report using `mafm-audit-report/1.0`;
- `report_schema.json`: JSON Schema for external validation;
- `standard_report_index.csv`: evidence role, source path, required status, dimensions and SHA-256;
- `SHA256SUMS.txt`: integrity manifest over every generated output;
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
- `expanded_checkpoint_human1677_metrics.csv`, `expanded_checkpoint_mouse301_metrics.csv` and `expanded_checkpoint_paired_bootstrap.csv`: five-checkpoint frozen-transfer results for Geneformer-V1-10M, Geneformer-V2-104M, Geneformer-V2-316M, scGPT whole-human and scGPT brain;
- `checkpoint_inventory.csv`: checkpoint family, scale, official pretraining scope, source, license terms, input ceiling and file hashes;
- `audit_report.md`: human-readable report.
- `environment_manifest.json`: Python, platform, dependency versions and
  SHA-256 digests for every executable MAFM-Audit module.

Strict mode exits with status 2 when any required evidence table is missing. Non-strict mode records missing evidence as an explicit warning and never silently substitutes data.

## Software method contribution

MAFM-Audit formalizes four objects: the declared mapping estimand,
expression-weighted visibility, a domain-aware evaluation envelope and a
schema-validated evidence report. Version 0.3.0 adds an installed-package
`demo` command using a bundled synthetic standard fixture and emits an
environment manifest. The reference test suite checks strict/non-strict
behavior, schema conformance, output completeness, demo execution and SHA-256
verification. GitHub Actions installs the package, runs the tests, exercises
all command interfaces and builds wheel and source distributions in a fresh
environment.

The report contract is defined in `REPORTING_STANDARD.md`. The public benchmark tables and synthetic package fixture are the release test material. Actual input data, models and embeddings remain under their upstream terms.

## Inputs

The report generator reads frozen analysis tables under `work/wp1`, `work/wp6`, `work/wp4`, `work/wp3` and `work/wp9_cross_tissue`. Public Heart Cell Atlas and PBMC matrices can be retrieved with `scripts/wp9_download_cross_tissue.py`; frozen embeddings are generated with `scripts/wp9_cross_tissue_embed.py`. Dependencies are pinned in `pyproject.toml` and `environment-lock.txt`; model hashes are recorded in `model_hashes.csv`; figure source data are stored in `outputs/manuscript_figures/`, `outputs/manuscript_figures_extended/`, and `benchmark_tables/`. The associated scripts and benchmark-table manifest document the remaining steps.

## Output semantics

The tool reports mapping-resource-dependent visibility, supervised label-transfer performance and grouped-holdout transportability. It does not emit a universal “usable” or “unusable” decision. Cells are prediction units, samples or donors are biological units, and seeds are computational repeats. Fixed-weight input perturbations are interpreted as sensitivity to input construction. The separate matched three-arm miniature experiment is a mechanism-controlled pretraining ablation; it is not a causal decomposition of Geneformer or scGPT pretraining. PBMC uses a filtered 3,346-gene panel, while Heart Cell Atlas preserves a full transcriptome; these denominators are maintained separately.

## Data and third-party terms

Original software is MIT licensed. GEO/gEAR datasets and Geneformer/scGPT checkpoints remain under their original terms. Derived benchmark tables are provided with complete provenance and checksums.

## Archival release

Run `release/make_manifest.py` to regenerate SHA-256 manifests. The public
repository is
<https://github.com/1186592936/inner-ear-mapping-aware-benchmark>. MAFM-Audit
v0.3.0 is identified by its immutable Git tag, GitHub Release assets and
SHA-256 manifest. The version-specific archive DOI is
<https://doi.org/10.5281/zenodo.25871017>. The concept DOI
<https://doi.org/10.5281/zenodo.25692986> resolves archived versions. Earlier
records remain at <https://doi.org/10.5281/zenodo.25696669> (v0.1.1) and
<https://doi.org/10.5281/zenodo.25692987> (v0.1.0).
The v0.5.0 external-validation extension is archived at
<https://doi.org/10.5281/zenodo.25903817>.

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

The expanded-checkpoint Supplementary Figure S9 is reproduced with:

```powershell
Rscript scripts/r_figures/checkpoint_expansion_figures.R
```
