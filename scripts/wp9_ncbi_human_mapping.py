"""NCBI-backed human symbol resolution used by the cross-tissue audit."""

from __future__ import annotations

import gzip
import pathlib
import re


ROOT = pathlib.Path(__file__).resolve().parents[2]
NCBI_HUMAN = ROOT / "work/data/ncbi_human_gene_info.gz"


def load_ncbi_human_resolution() -> dict:
    """Resolve exact symbols and unique synonyms to current NCBI symbols."""
    exact: dict[str, str] = {}
    synonyms: dict[str, set[str]] = {}
    gene_symbol: dict[str, str] = {}
    gene_ensembl: dict[str, str] = {}
    with gzip.open(NCBI_HUMAN, "rt", errors="replace") as handle:
        header = [
            value.lstrip("#") for value in handle.readline().rstrip("\n").split("\t")
        ]
        for line in handle:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            gid = row.get("GeneID", "")
            symbol = row.get("Symbol", "")
            if not gid or not symbol or symbol == "-":
                continue
            exact[symbol] = gid
            gene_symbol[gid] = symbol
            for synonym in row.get("Synonyms", "").split("|"):
                if synonym and synonym != "-":
                    synonyms.setdefault(synonym.lower(), set()).add(gid)
            hit = re.search(r"Ensembl:(ENSG\d+)", row.get("dbXrefs", ""))
            if hit:
                gene_ensembl[gid] = hit.group(1)

    def resolve(input_symbol: str) -> dict:
        input_symbol = str(input_symbol)
        gid = exact.get(input_symbol, "")
        resolution = "exact_symbol" if gid else "unresolved"
        if not gid:
            hits = synonyms.get(input_symbol.lower(), set())
            if len(hits) == 1:
                gid = next(iter(hits))
                resolution = "unique_synonym"
            elif len(hits) > 1:
                resolution = "ambiguous_synonym"
        return {
            "input_symbol": input_symbol,
            "ncbi_gene_id": gid,
            "resolution": resolution,
            "current_symbol": gene_symbol.get(gid, ""),
            "ensembl_id": gene_ensembl.get(gid, ""),
        }

    return resolve
