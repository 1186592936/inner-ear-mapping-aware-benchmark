"""Long-budget scANVI baseline for the shared human tissue-organoid task."""

from __future__ import annotations

import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scvi
import torch
from sklearn.model_selection import GroupKFold


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
OUT = ROOT / "work/wp6/baselines/scanvi_human_transfer_B"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "work/scripts"))
from wp6_scanvi_baseline import run_mapping  # noqa: E402


def main():
    warnings.filterwarnings("ignore")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    x_log = sp.load_npz(WP3 / "wp3_human_combined_counts.npz").tocsr()
    counts = x_log.copy()
    counts.data = np.expm1(counts.data).astype(np.float32)
    obs = pd.read_csv(WP3 / "wp3_human_combined_obs.csv", index_col=0)
    var = pd.read_csv(WP3 / "wp3_human_combined_var.csv", index_col=0)
    y = obs["label"].astype(str).to_numpy()
    groups = obs["sample"].astype(str).to_numpy()
    domain = obs["domain"].astype(str).to_numpy()
    cells = obs.index.astype(str).to_numpy()
    genes = var.index.astype(str).to_numpy()

    jobs = []
    for k, (tr, te) in enumerate(GroupKFold(7).split(counts, y, groups=groups)):
        jobs.append(
            ("leave_one_sample", f"GroupKFold_7_samples_fold{k}", tr, te, 400 + k)
        )
    for train_domain, test_domain, seed in [
        ("tissue", "organoid", 500),
        ("organoid", "tissue", 501),
    ]:
        tr = np.flatnonzero(domain == train_domain)
        te = np.flatnonzero(domain == test_domain)
        jobs.append(
            (
                "cross_domain",
                f"{train_domain}_to_{test_domain}",
                tr,
                te,
                seed,
            )
        )

    rows, preds = [], []
    for index, (scheme, train_test, tr, te, seed) in enumerate(jobs, 1):
        print(
            f"scANVI human transfer {index}/{len(jobs)} {scheme} "
            f"{train_test} train={len(tr)} test={len(te)}",
            flush=True,
        )
        started = time.time()
        row, pred = run_mapping(
            counts,
            genes,
            cells,
            y,
            groups,
            tr,
            te,
            scheme,
            train_test,
            seed=seed,
            n_layers=2,
            n_latent=30,
            vae_epochs=150,
            scanvi_epochs=100,
            patience=20,
        )
        row["elapsed_s"] = time.time() - started
        rows.append(row)
        preds.append(pred)
        pd.DataFrame(rows).to_csv(OUT / "scanvi_metrics_by_fold.csv", index=False)
        pd.concat(preds, ignore_index=True).to_csv(
            OUT / "scanvi_predictions.partial.csv.gz", index=False
        )
    metrics = pd.DataFrame(rows)
    predictions = pd.concat(preds, ignore_index=True)
    metrics.to_csv(OUT / "scanvi_metrics_by_fold.csv", index=False)
    predictions.to_csv(OUT / "scanvi_predictions.csv.gz", index=False)
    summary = (
        metrics.groupby("scheme")[
            ["n_test", "accuracy", "balanced_accuracy", "macro_f1"]
        ]
        .agg({"n_test": "sum", "accuracy": "mean", "balanced_accuracy": "mean", "macro_f1": "mean"})
        .reset_index()
    )
    summary["model"] = "scanvi_human_transfer_B"
    summary["train_test"] = summary["scheme"].map(
        {"leave_one_sample": "GroupKFold_7_samples", "cross_domain": "both_directions"}
    )
    summary.to_csv(OUT / "scanvi_metrics.csv", index=False)
    meta = {
        "model": "scANVI configuration B",
        "n_layers": 2,
        "n_latent": 30,
        "vae_max_epochs": 150,
        "scanvi_max_epochs": 100,
        "early_stopping_patience": 20,
        "input": "GSE213796/GSE214099 shared six-class WP3 matrix after expm1 back-transform",
        "splits": "leave one of seven samples out; directed tissue-organoid transfer",
        "semi_supervised_rule": "target cells are Unknown during SCVI/SCANVI training and never contribute target labels",
        "scvi": scvi.__version__,
        "torch": torch.__version__,
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
