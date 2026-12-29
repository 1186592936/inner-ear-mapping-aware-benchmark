"""Reverse semi-supervised mapping from Luca adult utricle to GSE207817."""

from __future__ import annotations

import json
import pathlib
import time
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scvi
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
EXT = WP3 / "luca_external"
OUT = ROOT / "work/wp6/crosslab_bidirectional"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    warnings.filterwarnings("ignore")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    started = time.time()
    source_x = sp.load_npz(EXT / "counts_countlike.npz").tocsr().astype(np.float32)
    source_obs = pd.read_csv(EXT / "obs.csv", index_col=0)
    source_var = pd.read_csv(EXT / "var.csv", index_col=0)
    source_symbols = source_var["gene_symbol"].astype(str).to_numpy()

    external_x = sp.load_npz(WP3 / "utricle_subset_counts.npz").tocsr()
    external_obs = pd.read_csv(WP3 / "utricle_subset_obs.csv", index_col=0)
    external_var = pd.read_csv(WP3 / "utricle_subset_var.csv", index_col=0)
    use = external_obs["cell_type"].astype(str).ne("Hair cell precursors").to_numpy()
    external_x = external_x[use].copy()
    external_x.data = np.expm1(external_x.data).astype(np.float32)
    external_obs = external_obs.loc[use].copy()
    external_symbols = external_var["gene_symbol"].astype(str).to_numpy()
    source_map = {}
    for i, symbol in enumerate(source_symbols):
        source_map.setdefault(symbol, i)
    external_map = {}
    for i, symbol in enumerate(external_symbols):
        external_map.setdefault(symbol, i)
    genes = sorted(set(source_map) & set(external_map))
    source_x = source_x[:, [source_map[g] for g in genes]].tocsr()
    external_x = external_x[:, [external_map[g] for g in genes]].tocsr()

    source_y = source_obs["coarse_label"].astype(str).to_numpy()
    external_y = np.where(
        external_obs["cell_type"].astype(str).str.contains("HC"),
        "Hair",
        "Supporting",
    )
    labels = np.concatenate([source_y, np.repeat("Unknown", external_x.shape[0])])
    batches = np.concatenate(
        [
            "src_" + source_obs["group"].astype(str).to_numpy(),
            "target_" + external_obs["Sample"].astype(str).to_numpy(),
        ]
    )
    cells = np.concatenate(
        [
            "src_" + source_obs.index.astype(str).to_numpy(),
            "target_" + external_obs.index.astype(str).to_numpy(),
        ]
    )
    matrix = sp.vstack([source_x, external_x], format="csr").astype(np.float32)
    adata = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(
            {"labels": pd.Categorical(labels), "batch": pd.Categorical(batches)},
            index=cells,
        ),
        var=pd.DataFrame(index=genes),
    )
    adata.layers["counts"] = adata.X.copy()
    scvi.settings.seed = 600
    scvi.model.SCVI.setup_anndata(
        adata, layer="counts", batch_key="batch", labels_key="labels"
    )
    vae = scvi.model.SCVI(
        adata,
        n_layers=2,
        n_latent=30,
        gene_likelihood="nb",
        dispersion="gene",
    )
    vae.train(
        max_epochs=150,
        batch_size=256,
        early_stopping=True,
        early_stopping_patience=20,
        enable_progress_bar=False,
        plan_kwargs={"lr": 1e-3, "weight_decay": 1e-4},
    )
    model = scvi.model.SCANVI.from_scvi_model(
        vae, unlabeled_category="Unknown", labels_key="labels"
    )
    model.train(
        max_epochs=100,
        batch_size=256,
        early_stopping=True,
        early_stopping_patience=20,
        enable_progress_bar=False,
        plan_kwargs={"lr": 1e-3, "weight_decay": 1e-4},
    )
    pred_all = np.asarray(model.predict(adata))
    pred = pred_all[source_x.shape[0] :]
    row = {
        "model": "scANVI_B_Luca_to_GSE207817",
        "n_source": source_x.shape[0],
        "n_target": external_x.shape[0],
        "n_common_genes": len(genes),
        "accuracy": accuracy_score(external_y, pred),
        "balanced_accuracy": balanced_accuracy_score(external_y, pred),
        "macro_f1": f1_score(external_y, pred, average="macro"),
        "vae_epochs": int(vae.history["elbo_train"].shape[0]),
        "scanvi_epochs": int(model.history["elbo_train"].shape[0]),
        "elapsed_s": time.time() - started,
    }
    pd.DataFrame([row]).to_csv(OUT / "reverse_scanvi_metrics.csv", index=False)
    pd.DataFrame(
        {
            "cell": external_obs.index.astype(str),
            "Sample": external_obs["Sample"].astype(str),
            "true_label": external_y,
            "predicted_label": pred,
            "correct": external_y == pred,
        }
    ).to_csv(OUT / "reverse_scanvi_predictions.csv.gz", index=False)
    meta = {
        "model": "scANVI configuration B",
        "n_layers": 2,
        "n_latent": 30,
        "vae_max_epochs": 150,
        "scanvi_max_epochs": 100,
        "patience": 20,
        "target_labels_used_for_training": False,
        "direction": "Luca author labels -> GSE207817 coarse labels",
        "target_role": "GSE207817 target cells enter as Unknown for expression-only reference mapping",
        "scvi": scvi.__version__,
        "torch": torch.__version__,
    }
    (OUT / "reverse_scanvi_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(json.dumps(row, indent=2), flush=True)


if __name__ == "__main__":
    main()
