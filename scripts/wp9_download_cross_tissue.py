"""Download public Heart Cell Atlas and PBMC datasets through scvi-tools."""

from __future__ import annotations

import pathlib

import anndata as ad


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "work/data/external_cross_organ"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    from scvi.data import heart_cell_atlas_subsampled, pbmc_dataset

    heart_path = OUT / "hca_subsampled_20k.h5ad"
    if not heart_path.exists():
        heart = heart_cell_atlas_subsampled(
            save_path=str(OUT), remove_nuisance_clusters=False
        )
        heart.write_h5ad(heart_path)

    pbmc_path = OUT / "pbmc_12039.h5ad"
    if not pbmc_path.exists():
        pbmc = pbmc_dataset(
            save_path=str(OUT), remove_extracted_data=False
        )
        pbmc.write_h5ad(pbmc_path)

    print(
        {
            "heart": str(heart_path),
            "pbmc": str(pbmc_path),
        }
    )


if __name__ == "__main__":
    main()
