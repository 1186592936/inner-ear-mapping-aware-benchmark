"""One-command JSON + CSV + Markdown audit report generator."""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import pandas as pd


def copy_if(path: pathlib.Path, out: pathlib.Path, target_name: str):
    if path.exists():
        shutil.copyfile(path, out / target_name)
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    out = pathlib.Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    mapping_signals = [
        (root / "work/wp1/wp1_ncbi_representability_summary.csv", "mapping_ncbi_gene_level.csv"),
        (root / "work/wp1/wp1_ncbi_expression_weighted.csv", "mapping_ncbi_expression_weighted.csv"),
        (root / "work/gse137299/representability/GSE137299_stage_visible_expression_summary.csv", "mapping_gse137299_stage.csv"),
        (root / "work/wp6/modules/module_mapping_summary.csv", "module_mapping_summary.csv"),
        (root / "work/wp6/modules/biotype_mapping_summary.csv", "biotype_mapping_summary.csv"),
        (root / "work/wp6/modules/adjusted_module_hcop_loss_logistic.csv", "adjusted_module_mapping.csv"),
    ]
    benchmark_signals = [
        (root / "work/wp3/wp3_utricle_metrics.csv", "foundation_human_utricle_metrics.csv"),
        (root / "work/wp3/wp3_human_metrics.csv", "foundation_tissue_organoid_metrics.csv"),
        (root / "work/wp4/native_context/native_full_finetune_fresh_runs.csv", "native_full_finetune_runs.csv"),
        (root / "work/wp6/baselines/conventional_baselines_metrics.csv", "conventional_baseline_metrics.csv"),
        (root / "work/wp6/baselines/foundation_vs_baseline_paired_bootstrap.csv", "foundation_vs_baseline_paired.csv"),
        (root / "work/wp6/statistics/sample_level_exact_signflip_tests.csv", "sample_level_exact_signflip_tests.csv"),
        (root / "work/wp6/baselines/scanvi_metrics.csv", "scanvi_primary_metrics.csv"),
        (root / "work/wp6/baselines/scanvi_vs_comparators_paired_bootstrap.csv", "scanvi_vs_comparators_paired.csv"),
        (root / "work/wp6/controlled/controlled_intervention_summary.csv", "controlled_mapping_intervention_summary.csv"),
        (root / "work/wp6/controlled/controlled_intervention_paired_seed_deltas.csv", "controlled_mapping_intervention_paired_deltas.csv"),
        (root / "work/wp6/external_luca/external_transfer_metrics.csv", "independent_adult_utricle_external_transfer.csv"),
        (root / "work/wp6/external_luca/external_leave_sample_metrics.csv", "independent_adult_utricle_leave_sample.csv"),
        (root / "work/wp6/external_hiedra/external_transfer_metrics.csv", "independent_fetal_vestibular_external_transfer.csv"),
        (root / "work/wp6/crosslab_bidirectional/reverse_luca_to_gse207817_metrics.csv", "reverse_crosslab_transfer.csv"),
        (root / "outputs/manuscript_figures/transportability_envelope_source.csv", "transportability_envelope.csv"),
        (root / "work/wp3/luca_official_metadata/luca_donor_proxy_registry.csv", "official_sample_metadata.csv"),
        (root / "work/wp3/luca_official_metadata/official_metadata_audit.json", "official_metadata_audit.json"),
        (root / "work/wp6/statistics/luca_donor_proxy/donor_proxy_cluster_registry.csv", "donor_proxy_cluster_registry.csv"),
        (root / "work/wp6/statistics/luca_donor_proxy/fixed_transfer_donor_cluster_bootstrap.csv", "fixed_transfer_donor_cluster_bootstrap.csv"),
        (root / "work/wp6/statistics/luca_donor_proxy/fixed_transfer_paired_donor_cluster_bootstrap.csv", "fixed_transfer_paired_donor_cluster_bootstrap.csv"),
        (root / "work/wp6/statistics/luca_donor_proxy/leave_one_donor_proxy_out_cluster_bootstrap.csv", "leave_one_donor_proxy_out_cluster_bootstrap.csv"),
        (root / "work/wp6/statistics/luca_donor_proxy/leave_one_donor_proxy_out_per_donor_metrics.csv", "leave_one_donor_proxy_out_per_donor_metrics.csv"),
        (root / "work/wp7/matched_pretraining/enhanced/matched_pretraining_ablation_metrics.csv", "matched_pretraining_ablation_metrics.csv"),
        (root / "work/wp7/matched_pretraining/enhanced/matched_pretraining_ablation_summary.csv", "matched_pretraining_ablation_summary.csv"),
        (root / "work/wp7/matched_pretraining/enhanced/label_permutation_controls.csv", "matched_pretraining_label_permutation_controls.csv"),
        (root / "work/wp7/matched_pretraining/synthesis/matched_pretraining_paired_contrasts.csv", "matched_pretraining_paired_contrasts.csv"),
        (root / "work/wp7/matched_pretraining/synthesis/matched_pretraining_permutation_summary.csv", "matched_pretraining_permutation_summary.csv"),
        (root / "work/wp7/matched_pretraining/synthesis/matched_pretraining_embedding_geometry.csv", "matched_pretraining_embedding_geometry.csv"),
        (root / "work/wp7/matched_pretraining/synthesis/matched_pretraining_embedding_geometry_summary.csv", "matched_pretraining_embedding_geometry_summary.csv"),
    ]
    risk_signals = [
        (root / "work/wp6/risk_score/composite_risk_validation_metrics.csv", "composite_risk_validation_metrics.csv"),
    ]
    presence = {}
    for path, name in mapping_signals + benchmark_signals + risk_signals:
        presence[name] = copy_if(path, out, name)
    report = {
        "software": "inner-ear-map-audit",
        "version": "0.1.1",
        "reporting_standard_version": "0.1.1",
        "root": str(root),
        "files_present": presence,
        "required_fields": {
            "visibility": ["gene_level", "expression_weighted", "cell_type_or_domain_stratified"],
            "mapping": ["mapping_resource", "mapping_policy"],
            "evaluation": ["split_type", "source_domain", "target_domain", "prediction_unit", "biological_unit"],
            "adaptation": ["zero_shot", "frozen_head", "native_full_parameter"],
        },
        "warnings": [
            "Different mapping resources, policies or denominators are not interchangeable.",
            "Cells are prediction units; samples/donors are biological units; seeds are computational repeats.",
            "A visibility fraction is not a universal per-cell usability threshold.",
            "Native-context and short-context training results must not be pooled.",
            "Fixed-weight input perturbations identify sensitivity to the audited input construction, not the causal effect of pretraining.",
            "Multiple-mapping policies estimate different scientific targets and are not data-cleaning errors.",
            "Luca donor proxies are audited de-identified operational units for three specimens, not private medical-record identifiers or claims of linkage beyond those specimens.",
            "The matched three-arm pretraining experiment is a miniature mechanism-controlled causal ablation, not a causal decomposition of Geneformer or scGPT pretraining.",
        ],
        "primary_outcomes": [
            "expression-weighted visibility",
            "sample-held-out balanced accuracy",
            "directed domain-transfer balanced accuracy",
            "paired full-adaptation minus frozen-head balanced accuracy",
        ],
        "mission": "mapping-aware audit and supervised label-transfer benchmark",
    }
    (out / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Public standard table bundles.
    if (out / "foundation_human_utricle_metrics.csv").exists():
        shutil.copyfile(
            out / "foundation_human_utricle_metrics.csv",
            out / "benchmark_summary.csv",
        )
    else:
        pd.DataFrame().to_csv(out / "benchmark_summary.csv", index=False)
    if (out / "module_mapping_summary.csv").exists():
        shutil.copyfile(out / "module_mapping_summary.csv", out / "module_summary.csv")
    else:
        pd.DataFrame().to_csv(out / "module_summary.csv", index=False)
    if (out / "composite_risk_validation_metrics.csv").exists():
        shutil.copyfile(
            out / "composite_risk_validation_metrics.csv", out / "risk_summary.csv"
        )
    else:
        pd.DataFrame().to_csv(out / "risk_summary.csv", index=False)
    if (out / "mapping_ncbi_gene_level.csv").exists():
        shutil.copyfile(out / "mapping_ncbi_gene_level.csv", out / "mapping_summary.csv")
    else:
        pd.DataFrame().to_csv(out / "mapping_summary.csv", index=False)

    lines = [
        "# Mapping-aware inner-ear foundation-model audit",
        "",
        "This report separates mapping-resource visibility, vocabulary membership, sample/domain transfer and supervised adaptation.",
        "",
        "## Required reporting fields",
        "",
        "- mapping_resource and mapping_policy;",
        "- gene-level, expression-weighted and stratified visibility;",
        "- random-cell and whole-sample/domain results;",
        "- frozen head and full-parameter adaptation separately.",
        "",
        "## Decision boundary",
        "",
        "No universal usable/unusable threshold is produced. Review the copied CSV tables and JSON warnings.",
        "",
        "The Luca metadata are de-identified specimen-level operational donor proxies. Private medical-record identifiers are neither required nor published. The matched pretraining experiment is a three-arm miniature mechanism analysis and is reported separately from fixed-weight input interventions and from full Geneformer/scGPT pretraining.",
        "",
        "## Reproduction contract",
        "",
        "Keep random-cell folds, whole-sample splits and directed domain transfers separate. Report biological sample/donor counts independently of cells and computational seeds. Pair every adaptation contrast on identical cells, labels and partitions.",
    ]
    (out / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "files_present": presence}, indent=2))


if __name__ == "__main__":
    main()
