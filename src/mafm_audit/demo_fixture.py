"""Bundled synthetic evidence used by ``mafm-audit demo``.

The fixture is deliberately synthetic.  It tests the executable report
contract without redistributing third-party patient data or model files.
"""

from __future__ import annotations

import pathlib


FIXTURE_FILES = {
    "work/wp1/wp1_ncbi_representability_summary.csv": """resource,visible_percent
NCBI,90.0
""",
    "work/wp1/wp1_ncbi_expression_weighted.csv": """model,visible_percent
Geneformer,91.0
""",
    "work/wp3/wp3_utricle_metrics.csv": """model,balanced_accuracy
Geneformer,0.90
""",
    "work/wp6/baselines/conventional_baselines_metrics.csv": """model,balanced_accuracy
HVG-logistic,0.95
""",
    "work/wp6/risk_score/composite_risk_validation_metrics.csv": """model,auroc
Geneformer,0.80
""",
    "work/wp9_cross_tissue/cross_tissue_all_summary.csv": """dataset,split_type,method,balanced_accuracy_mean
heart,random_stratified5,HVG-logistic,0.95
""",
    "work/wp9_cross_tissue/heart_gene_visibility_summary.csv": """model,percent_genes
Geneformer,75.0
""",
    "work/wp9_cross_tissue/pbmc_gene_visibility_summary.csv": """model,percent_genes
Geneformer,99.0
""",
    "work/wp10_checkpoint_expansion/model_inventory.csv": """model,weights_sha256
Geneformer-V2-104M,synthetic-fixture-not-a-model-hash
""",
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_human1677_metrics.csv": """model,balanced_accuracy
Geneformer-V2-104M,0.89
""",
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_mouse301_metrics.csv": """model,balanced_accuracy
Geneformer-V2-104M,0.72
""",
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_paired_bootstrap.csv": """delta_pp,ci95_low_pp,ci95_high_pp
0.0,-1.0,1.0
""",
}


def write_demo_fixture(root: pathlib.Path) -> pathlib.Path:
    """Materialize the versioned synthetic fixture under ``root``."""

    root = pathlib.Path(root)
    for relative, content in FIXTURE_FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    return root
