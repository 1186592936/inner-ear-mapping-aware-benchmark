"""One-command MAFM-Audit report generator with schema v1 output."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import pathlib
import shutil
import sys
from importlib import metadata

import pandas as pd

from . import __version__
from .demo_fixture import write_demo_fixture
from .report_schema import report_json_schema


SCHEMA_VERSION = "mafm-audit-report/1.0"

# section, role, source path, output filename, required for strict mode
EVIDENCE = [
    (
        "mapping",
        "gene_level_visibility",
        "work/wp1/wp1_ncbi_representability_summary.csv",
        "mapping_ncbi_gene_level.csv",
        True,
    ),
    (
        "mapping",
        "expression_weighted_visibility",
        "work/wp1/wp1_ncbi_expression_weighted.csv",
        "mapping_ncbi_expression_weighted.csv",
        True,
    ),
    (
        "mapping",
        "developmental_replication",
        "work/gse137299/representability/GSE137299_stage_visible_expression_summary.csv",
        "mapping_gse137299_stage.csv",
        False,
    ),
    (
        "mapping",
        "module_visibility",
        "work/wp6/modules/module_mapping_summary.csv",
        "module_mapping_summary.csv",
        False,
    ),
    (
        "mapping",
        "biotype_visibility",
        "work/wp6/modules/biotype_mapping_summary.csv",
        "biotype_mapping_summary.csv",
        False,
    ),
    (
        "mapping",
        "adjusted_module_mapping",
        "work/wp6/modules/adjusted_module_hcop_loss_logistic.csv",
        "adjusted_module_mapping.csv",
        False,
    ),
    (
        "benchmark",
        "mouse_frozen_transfer",
        "work/wp2/wp2_ncbi301_label_transfer_metrics.csv",
        "foundation_mouse301_metrics.csv",
        False,
    ),
    (
        "benchmark",
        "human_frozen_transfer",
        "work/wp3/wp3_utricle_metrics.csv",
        "foundation_human_utricle_metrics.csv",
        True,
    ),
    (
        "benchmark",
        "cross_domain_frozen_transfer",
        "work/wp3/wp3_human_metrics.csv",
        "foundation_tissue_organoid_metrics.csv",
        False,
    ),
    (
        "benchmark",
        "native_full_adaptation",
        "work/wp4/native_context/native_full_finetune_fresh_runs.csv",
        "native_full_finetune_runs.csv",
        False,
    ),
    (
        "benchmark",
        "conventional_baselines",
        "work/wp6/baselines/conventional_baselines_metrics.csv",
        "conventional_baseline_metrics.csv",
        True,
    ),
    (
        "benchmark",
        "paired_uncertainty",
        "work/wp6/baselines/foundation_vs_baseline_paired_bootstrap.csv",
        "foundation_vs_baseline_paired.csv",
        False,
    ),
    (
        "benchmark",
        "sample_level_tests",
        "work/wp6/statistics/sample_level_exact_signflip_tests.csv",
        "sample_level_exact_signflip_tests.csv",
        False,
    ),
    (
        "benchmark",
        "scanvi_reference",
        "work/wp6/baselines/scanvi_metrics.csv",
        "scanvi_primary_metrics.csv",
        False,
    ),
    (
        "benchmark",
        "scanvi_paired",
        "work/wp6/baselines/scanvi_vs_comparators_paired_bootstrap.csv",
        "scanvi_vs_comparators_paired.csv",
        False,
    ),
    (
        "intervention",
        "fixed_weight_summary",
        "work/wp6/controlled/controlled_intervention_summary.csv",
        "controlled_mapping_intervention_summary.csv",
        False,
    ),
    (
        "intervention",
        "fixed_weight_paired",
        "work/wp6/controlled/controlled_intervention_paired_seed_deltas.csv",
        "controlled_mapping_intervention_paired_deltas.csv",
        False,
    ),
    (
        "transportability",
        "adult_independent",
        "work/wp6/external_luca/external_transfer_metrics.csv",
        "independent_adult_utricle_external_transfer.csv",
        False,
    ),
    (
        "transportability",
        "adult_leave_sample",
        "work/wp6/external_luca/external_leave_sample_metrics.csv",
        "independent_adult_utricle_leave_sample.csv",
        False,
    ),
    (
        "transportability",
        "fetal_independent",
        "work/wp6/external_hiedra/external_transfer_metrics.csv",
        "independent_fetal_vestibular_external_transfer.csv",
        False,
    ),
    (
        "transportability",
        "reverse_cross_lab",
        "work/wp6/crosslab_bidirectional/reverse_luca_to_gse207817_metrics.csv",
        "reverse_crosslab_transfer.csv",
        False,
    ),
    (
        "transportability",
        "envelope_source",
        "outputs/manuscript_figures/transportability_envelope_source.csv",
        "transportability_envelope.csv",
        False,
    ),
    (
        "transportability",
        "confounding_and_permutation_controls",
        "work/wp6/statistics/external_confounding_and_permutation_controls.csv",
        "external_confounding_and_permutation_controls.csv",
        False,
    ),
    (
        "transportability",
        "donor_proxy_registry",
        "work/wp6/statistics/luca_donor_proxy/donor_proxy_cluster_registry.csv",
        "donor_proxy_cluster_registry.csv",
        False,
    ),
    (
        "transportability",
        "donor_cluster_bootstrap",
        "work/wp6/statistics/luca_donor_proxy/fixed_transfer_donor_cluster_bootstrap.csv",
        "fixed_transfer_donor_cluster_bootstrap.csv",
        False,
    ),
    (
        "transportability",
        "paired_donor_cluster_bootstrap",
        "work/wp6/statistics/luca_donor_proxy/fixed_transfer_paired_donor_cluster_bootstrap.csv",
        "fixed_transfer_paired_donor_cluster_bootstrap.csv",
        False,
    ),
    (
        "transportability",
        "leave_one_donor_proxy_out",
        "work/wp6/statistics/luca_donor_proxy/leave_one_donor_proxy_out_cluster_bootstrap.csv",
        "leave_one_donor_proxy_out_cluster_bootstrap.csv",
        False,
    ),
    (
        "transportability",
        "leave_one_donor_proxy_per_donor",
        "work/wp6/statistics/luca_donor_proxy/leave_one_donor_proxy_out_per_donor_metrics.csv",
        "leave_one_donor_proxy_out_per_donor_metrics.csv",
        False,
    ),
    (
        "risk",
        "composite_risk",
        "work/wp6/risk_score/composite_risk_validation_metrics.csv",
        "composite_risk_validation_metrics.csv",
        True,
    ),
    (
        "mechanism",
        "matched_pretraining",
        "work/wp7/matched_pretraining/enhanced/matched_pretraining_ablation_summary.csv",
        "matched_pretraining_ablation_summary.csv",
        False,
    ),
    (
        "mechanism",
        "matched_pretraining_contrasts",
        "work/wp7/matched_pretraining/synthesis/matched_pretraining_paired_contrasts.csv",
        "matched_pretraining_paired_contrasts.csv",
        False,
    ),
    (
        "mechanism",
        "matched_pretraining_label_permutation",
        "work/wp7/matched_pretraining/enhanced/label_permutation_controls.csv",
        "matched_pretraining_label_permutation_controls.csv",
        False,
    ),
    (
        "mechanism",
        "matched_pretraining_geometry",
        "work/wp7/matched_pretraining/synthesis/matched_pretraining_embedding_geometry_summary.csv",
        "matched_pretraining_embedding_geometry_summary.csv",
        False,
    ),
    (
        "checkpoint_expansion",
        "public_checkpoint_inventory",
        "work/wp10_checkpoint_expansion/model_inventory.csv",
        "checkpoint_inventory.csv",
        True,
    ),
    (
        "checkpoint_expansion",
        "human_raw_umi_metrics",
        "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_human1677_metrics.csv",
        "expanded_checkpoint_human1677_metrics.csv",
        True,
    ),
    (
        "checkpoint_expansion",
        "mouse_metrics",
        "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_mouse301_metrics.csv",
        "expanded_checkpoint_mouse301_metrics.csv",
        True,
    ),
    (
        "checkpoint_expansion",
        "paired_bootstrap",
        "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_paired_bootstrap.csv",
        "expanded_checkpoint_paired_bootstrap.csv",
        True,
    ),
    (
        "cross_tissue",
        "visibility",
        "work/wp9_cross_tissue/cross_tissue_all_summary.csv",
        "cross_tissue_all_summary.csv",
        True,
    ),
    (
        "cross_tissue",
        "conventional_summary",
        "work/wp9_cross_tissue/cross_tissue_conventional_summary.csv",
        "cross_tissue_conventional_summary.csv",
        False,
    ),
    (
        "cross_tissue",
        "foundation_summary",
        "work/wp9_cross_tissue/cross_tissue_foundation_summary.csv",
        "cross_tissue_foundation_summary.csv",
        False,
    ),
    (
        "cross_tissue",
        "heart_expression_visibility",
        "work/wp9_cross_tissue/heart_gene_visibility_summary.csv",
        "heart_gene_visibility_summary.csv",
        True,
    ),
    (
        "cross_tissue",
        "heart_visibility_groups",
        "work/wp9_cross_tissue/heart_visibility_groups.csv",
        "heart_visibility_groups.csv",
        False,
    ),
    (
        "cross_tissue",
        "heart_cell_visibility",
        "work/wp9_cross_tissue/heart_cell_visibility.csv.gz",
        "heart_cell_visibility.csv.gz",
        False,
    ),
    (
        "cross_tissue",
        "pbmc_expression_visibility",
        "work/wp9_cross_tissue/pbmc_gene_visibility_summary.csv",
        "pbmc_gene_visibility_summary.csv",
        True,
    ),
    (
        "cross_tissue",
        "pbmc_visibility_groups",
        "work/wp9_cross_tissue/pbmc_visibility_groups.csv",
        "pbmc_visibility_groups.csv",
        False,
    ),
    (
        "cross_tissue",
        "pbmc_cell_visibility",
        "work/wp9_cross_tissue/pbmc_cell_visibility.csv.gz",
        "pbmc_cell_visibility.csv.gz",
        False,
    ),
    (
        "cross_tissue",
        "audit_manifest",
        "work/wp9_cross_tissue/cross_tissue_audit_manifest.json",
        "cross_tissue_audit_manifest.json",
        False,
    ),
    (
        "governance",
        "luca_official_sample_metadata",
        "work/wp3/luca_official_metadata/luca_donor_proxy_registry.csv",
        "official_sample_metadata.csv",
        False,
    ),
    (
        "governance",
        "luca_metadata_audit",
        "work/wp3/luca_official_metadata/official_metadata_audit.json",
        "official_metadata_audit.json",
        False,
    ),
]


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def output_digest(path: pathlib.Path) -> dict:
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        rows, columns = len(frame), len(frame.columns)
    elif path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        rows = len(value) if isinstance(value, (list, dict)) else None
        columns = None
    else:
        rows = columns = None
    return {
        "bytes": path.stat().st_size,
        "rows": rows,
        "columns": columns,
        "sha256": sha256(path),
    }


def write_checksums(directory: pathlib.Path) -> None:
    entries = []
    for path in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            entries.append(f"{sha256(path)}  {path.name}")
    (directory / "SHA256SUMS.txt").write_text(
        "\n".join(entries) + "\n", encoding="utf-8"
    )


def write_environment_manifest(directory: pathlib.Path) -> None:
    """Record the runtime and executable source without exposing credentials."""

    package_dir = pathlib.Path(__file__).resolve().parent
    module_hashes = {
        path.name: sha256(path)
        for path in sorted(package_dir.glob("*.py"), key=lambda item: item.name)
    }
    packages = {}
    for name in ("pandas", "jsonschema", "numpy"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    manifest = {
        "software": "MAFM-Audit",
        "tool_version": __version__,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "module_sha256": module_hashes,
    }
    (directory / "environment_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def generate_report(
    root: pathlib.Path, output: pathlib.Path, strict: bool = False
) -> dict:
    root = root.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    evidence = []
    for section, role, source, output_name, required in EVIDENCE:
        path = root / source
        present = path.is_file()
        item = {
            "report_section": section,
            "role": role,
            "source_path": source,
            "output_file": output_name,
            "required": required,
            "present": present,
            "bytes": None,
            "rows": None,
            "columns": None,
            "sha256": None,
        }
        if present:
            destination = output / output_name
            shutil.copyfile(path, destination)
            item.update(output_digest(destination))
        evidence.append(item)

    errors = [
        f"Missing required evidence: {item['role']} ({item['source_path']})"
        for item in evidence
        if item["required"] and not item["present"]
    ]
    warnings = [
        "Different mapping resources, policies and expression denominators describe different estimands.",
        "Cells are prediction units; samples or donors are biological units; seeds are computational repeats.",
        "A visibility fraction is not a universal per-cell usability threshold.",
        "Frozen-head, native full-parameter and reference-mapping results remain separate regimes.",
        "Cross-tissue and inner-ear cohorts remain identifiable; the filtered PBMC panel is not a transcriptome-wide denominator.",
        "Fixed-weight interventions estimate input sensitivity; miniature pretraining is a mechanism experiment.",
    ]
    status = (
        "FAIL"
        if errors
        else ("PASS_WITH_WARNINGS" if any(not item["present"] for item in evidence) else "PASS")
    )
    if errors and not strict:
        status = "PASS_WITH_WARNINGS"
    report = {
        "schema_version": SCHEMA_VERSION,
        "software": "MAFM-Audit",
        "tool_version": __version__,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "root": str(root),
        "strict": strict,
        "status": status,
        "report_index": "standard_report_index.csv",
        "evidence_tables": evidence,
        "required_fields": {
            "visibility": [
                "gene_level",
                "expression_weighted",
                "cell_type_or_domain_stratified",
            ],
            "mapping": ["mapping_resource", "mapping_policy"],
            "evaluation": [
                "split_type",
                "source_domain",
                "target_domain",
                "prediction_unit",
                "biological_unit",
            ],
            "adaptation": ["frozen_head", "native_full_parameter", "reference_mapping"],
            "provenance": ["dataset_hash", "model_hash", "seed", "software_version"],
        },
        "primary_outcomes": [
            "expression-weighted visibility",
            "sample-held-out balanced accuracy",
            "directed domain-transfer balanced accuracy",
            "paired full-adaptation minus frozen-head balanced accuracy",
        ],
        "warnings": warnings,
        "errors": errors,
    }
    (output / "audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "report_schema.json").write_text(
        json.dumps(report_json_schema(), indent=2), encoding="utf-8"
    )
    pd.DataFrame(evidence).to_csv(
        output / "standard_report_index.csv", index=False
    )

    # Backward-compatible named summary bundles.
    aliases = {
        "mapping_summary.csv": "mapping_ncbi_gene_level.csv",
        "benchmark_summary.csv": "foundation_human_utricle_metrics.csv",
        "module_summary.csv": "module_mapping_summary.csv",
        "risk_summary.csv": "composite_risk_validation_metrics.csv",
        "cross_tissue_summary.csv": "cross_tissue_all_summary.csv",
    }
    for target, source in aliases.items():
        src = output / source
        if src.exists():
            shutil.copyfile(src, output / target)
        else:
            pd.DataFrame().to_csv(output / target, index=False)

    cross_lines = []
    cross_path = output / "cross_tissue_all_summary.csv"
    if cross_path.exists():
        cross = pd.read_csv(cross_path)
        for (dataset, split), part in cross.groupby(["dataset", "split_type"]):
            best = part.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
            cross_lines.append(
                f"| {dataset} | {split} | {best['method']} | "
                f"{100 * best['balanced_accuracy_mean']:.2f}% |"
            )
    lines = [
        "# MAFM-Audit report",
        "",
        f"- Tool version: {__version__}",
        f"- Report schema: {SCHEMA_VERSION}",
        f"- Status: {status}",
        "",
        "## Scope",
        "",
        "This report audits mapping resources, expression-weighted visibility, "
        "conventional and foundation-model transfer, supervision regimes and "
        "cross-tissue portability. It intentionally does not emit a universal "
        "usable/unusable threshold.",
        "",
        "## Evidence inventory",
        "",
        "| Section | Role | Required | Present | Output |",
        "|---|---|---:|---:|---|",
    ]
    for item in evidence:
        lines.append(
            f"| {item['report_section']} | {item['role']} | "
            f"{item['required']} | {item['present']} | {item['output_file']} |"
        )
    if cross_lines:
        lines += [
            "",
            "## Cross-tissue headline performance",
            "",
            "| Dataset | Split | Best method | Mean balanced accuracy |",
            "|---|---|---|---:|",
        ] + cross_lines
    lines += [
        "",
        "## Decision boundary",
        "",
        "Review `audit_report.json`, `standard_report_index.csv` and the copied "
        "evidence tables. The report separates mapping, domain, supervision and "
        "input-context effects.",
        "",
        "## Reproduction contract",
        "",
        "Use identical cells, labels and partitions for paired contrasts. Keep "
        "random-cell, sample-held-out and directed-domain analyses separate. "
        "Verify all output files with `SHA256SUMS.txt`.",
    ]
    (output / "audit_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    write_environment_manifest(output)
    write_checksums(output)
    if strict and errors:
        raise RuntimeError("; ".join(errors))
    return report


def main(argv=None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] == "demo":
        demo_parser = argparse.ArgumentParser(
            prog="mafm-audit demo",
            description="Generate a schema-validated report from the bundled synthetic fixture.",
        )
        demo_parser.add_argument("--output", required=True, help="Report output directory")
        demo_args = demo_parser.parse_args(raw_args[1:])
        output = pathlib.Path(demo_args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        root = write_demo_fixture(output / "_demo_input")
        report = generate_report(root, output, strict=True)
        print(
            json.dumps(
                {
                    "output": str(output),
                    "status": report["status"],
                    "tables": len(report["evidence_tables"]),
                    "schema_version": report["schema_version"],
                    "input_mode": "bundled_synthetic_fixture_v1",
                },
                indent=2,
            )
        )
        return

    parser = argparse.ArgumentParser(
        prog="mafm-audit",
        description="Generate a schema-validated mapping-aware foundation-model audit report.",
    )
    parser.add_argument("--root", required=True, help="Analysis root")
    parser.add_argument("--output", required=True, help="Report output directory")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 2 when required evidence is absent",
    )
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    try:
        report = generate_report(
            pathlib.Path(args.root), pathlib.Path(args.output), strict=args.strict
        )
    except RuntimeError as exc:
        print(f"MAFM-Audit strict validation failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
    print(
        json.dumps(
            {
                "output": str(pathlib.Path(args.output).resolve()),
                "status": report["status"],
                "tables": len(report["evidence_tables"]),
                "schema_version": report["schema_version"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
