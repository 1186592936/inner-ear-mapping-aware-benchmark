from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import unittest

import jsonschema
import pandas as pd

from mafm_audit.cli import generate_report, main


REQUIRED = {
    "work/wp1/wp1_ncbi_representability_summary.csv": pd.DataFrame(
        {"resource": ["NCBI"], "visible_percent": [90.0]}
    ),
    "work/wp1/wp1_ncbi_expression_weighted.csv": pd.DataFrame(
        {"model": ["Geneformer"], "visible_percent": [91.0]}
    ),
    "work/wp3/wp3_utricle_metrics.csv": pd.DataFrame(
        {"model": ["Geneformer"], "balanced_accuracy": [0.9]}
    ),
    "work/wp6/baselines/conventional_baselines_metrics.csv": pd.DataFrame(
        {"model": ["HVG-logistic"], "balanced_accuracy": [0.95]}
    ),
    "work/wp6/risk_score/composite_risk_validation_metrics.csv": pd.DataFrame(
        {"model": ["Geneformer"], "auroc": [0.8]}
    ),
    "work/wp9_cross_tissue/cross_tissue_all_summary.csv": pd.DataFrame(
        {
            "dataset": ["heart"],
            "split_type": ["random_stratified5"],
            "method": ["HVG-logistic"],
            "balanced_accuracy_mean": [0.95],
        }
    ),
    "work/wp9_cross_tissue/heart_gene_visibility_summary.csv": pd.DataFrame(
        {"model": ["Geneformer"], "percent_genes": [75.0]}
    ),
    "work/wp9_cross_tissue/pbmc_gene_visibility_summary.csv": pd.DataFrame(
        {"model": ["Geneformer"], "percent_genes": [99.0]}
    ),
    "work/wp10_checkpoint_expansion/model_inventory.csv": pd.DataFrame(
        {"model": ["Geneformer-V2-104M"], "weights_sha256": ["abc"]}
    ),
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_human1677_metrics.csv": pd.DataFrame(
        {"model": ["Geneformer-V2-104M"], "balanced_accuracy": [0.89]}
    ),
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_mouse301_metrics.csv": pd.DataFrame(
        {"model": ["Geneformer-V2-104M"], "balanced_accuracy": [0.72]}
    ),
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_paired_bootstrap.csv": pd.DataFrame(
        {"delta_pp": [0.0], "ci95_low_pp": [-1.0], "ci95_high_pp": [1.0]}
    ),
}


def make_root(root: pathlib.Path) -> None:
    for relative, frame in REQUIRED.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)


class MafmAuditTests(unittest.TestCase):
    def test_strict_report_is_complete_and_checksummed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory) / "input"
            output = pathlib.Path(directory) / "output"
            make_root(root)
            report = generate_report(root, output, strict=True)
            self.assertEqual(report["status"], "PASS_WITH_WARNINGS")
            self.assertEqual(report["schema_version"], "mafm-audit-report/1.0")
            required_outputs = [
                "audit_report.json",
                "report_schema.json",
                "standard_report_index.csv",
                "cross_tissue_summary.csv",
                "audit_report.md",
                "SHA256SUMS.txt",
            ]
            for name in required_outputs:
                self.assertTrue((output / name).is_file(), name)
            saved = json.loads((output / "audit_report.json").read_text())
            schema = json.loads((output / "report_schema.json").read_text())
            jsonschema.validate(saved, schema)
            self.assertEqual(saved["errors"], [])
            self.assertEqual(saved["tool_version"], "0.3.0")
            indexed = pd.read_csv(output / "standard_report_index.csv")
            self.assertTrue(
                indexed.loc[
                    indexed.required & indexed.present, "sha256"
                ].notna().all()
            )
            for line in (output / "SHA256SUMS.txt").read_text().splitlines():
                digest, name = line.split("  ", 1)
                actual = hashlib.sha256((output / name).read_bytes()).hexdigest()
                self.assertEqual(actual, digest)

    def test_strict_mode_rejects_missing_required_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory) / "input"
            output = pathlib.Path(directory) / "output"
            make_root(root)
            (root / REQUIRED.__iter__().__next__()).unlink()
            with self.assertRaises(RuntimeError):
                generate_report(root, output, strict=True)

    def test_non_strict_mode_reports_missing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory) / "input"
            output = pathlib.Path(directory) / "output"
            make_root(root)
            (root / REQUIRED.__iter__().__next__()).unlink()
            report = generate_report(root, output, strict=False)
            self.assertEqual(report["status"], "PASS_WITH_WARNINGS")
            self.assertTrue(report["errors"])

    def test_bundled_demo_command_is_one_call_and_checksummed(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "demo_report"
            main(["demo", "--output", str(output)])
            saved = json.loads((output / "audit_report.json").read_text())
            schema = json.loads((output / "report_schema.json").read_text())
            jsonschema.validate(saved, schema)
            self.assertEqual(saved["status"], "PASS_WITH_WARNINGS")
            self.assertEqual(saved["errors"], [])
            self.assertTrue((output / "_demo_input").is_dir())
            self.assertTrue((output / "environment_manifest.json").is_file())
            checksum_names = {
                line.split("  ", 1)[1]
                for line in (output / "SHA256SUMS.txt").read_text().splitlines()
            }
            self.assertIn("environment_manifest.json", checksum_names)
            self.assertIn("audit_report.json", checksum_names)


if __name__ == "__main__":
    unittest.main()
