"""Audit Luca/Dabdoub sample metadata and construct donor proxies.

This script deliberately separates a public, de-identified donor proxy from a
private patient identifier.  It parses the official Nature Communications
supplement, the transparent peer-review file distributed by Europe PMC, and
the GEO/BioSample provenance records.  It never infers an unreported clinical
attribute or a cross-cohort donor linkage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import zipfile
from io import BytesIO

import openpyxl
import pandas as pd
import pymupdf
from lxml import etree


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work/data/GSE244055"
SUPP = DATA / "supplementary"
OFFICIAL = SUPP / "official_excel"
PROVENANCE = DATA / "provenance"
LUCA = ROOT / "work/wp3/luca_external"
OUT = ROOT / "work/wp3/luca_official_metadata"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collapsed(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_supplement_pdfs() -> list[dict[str, object]]:
    """Extract and hash the official editorial/reporting documents."""

    outer = SUPP / "EuropePMC_PMC12764537_complete.zip"
    extracted = OUT / "official_documents"
    extracted.mkdir(exist_ok=True)
    with zipfile.ZipFile(outer) as archive:
        inner_payload = archive.read("PMC12764537_supplementaryFiles.zip")
    records: list[dict[str, object]] = []
    with zipfile.ZipFile(BytesIO(inner_payload)) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".pdf"):
                continue
            payload = archive.read(name)
            target = extracted / name
            target.write_bytes(payload)
            document = pymupdf.open(stream=payload, filetype="pdf")
            records.append(
                {
                    "file": name,
                    "bytes": len(payload),
                    "sha256": sha256_bytes(payload),
                    "pages": len(document),
                    "text_characters": sum(
                        len(page.get_text()) for page in document
                    ),
                }
            )
    return records


def pdf_evidence(path: pathlib.Path, phrases: list[str]) -> list[dict]:
    document = pymupdf.open(path)
    evidence = []
    for phrase in phrases:
        found = []
        for page_number, page in enumerate(document, start=1):
            text = collapsed(page.get_text())
            match = re.search(re.escape(phrase), text, flags=re.I)
            if match:
                start = max(0, match.start() - 260)
                end = min(len(text), match.end() + 520)
                found.append(
                    {
                        "page": page_number,
                        "phrase": phrase,
                        "context": text[start:end],
                    }
                )
        evidence.extend(found)
    return evidence


def article_evidence() -> list[dict[str, str]]:
    tree = etree.parse(str(DATA / "PMC12764537.xml"))
    text = collapsed(" ".join(tree.xpath("//body//text()")))
    phrases = [
        "six for scRNA-seq",
        "collected from an individual with vestibular schwannoma (scUntr-2",
        "Six human utricle samples were processed for scRNA-seq",
        "We enrolled 46 patients",
    ]
    output = []
    for phrase in phrases:
        match = re.search(re.escape(phrase), text, flags=re.I)
        if match:
            output.append(
                {
                    "phrase": phrase,
                    "context": text[
                        max(0, match.start() - 220) : min(
                            len(text), match.end() + 420
                        )
                    ],
                }
            )
    return output


def parse_official_patient_table() -> pd.DataFrame:
    workbook = openpyxl.load_workbook(
        OFFICIAL / "41467_2025_66358_MOESM3_ESM.xlsx",
        data_only=True,
        read_only=True,
    )
    sheet = workbook["SD 1a. Patients"]
    rows = []
    # Rows 6-11 are bulk RNA-seq and rows 13-18 are the six scRNA-seq
    # specimens used by this audit.
    for row_number in range(13, 19):
        values = [sheet.cell(row_number, column).value for column in range(1, 7)]
        if not values[0] or values[1] is None:
            continue
        rows.append(
            {
                "official_row": row_number,
                "official_sample_id": str(values[0]).strip(),
                "age": int(values[1]),
                "sex": str(values[2]).strip(),
                "side": str(values[3]).strip(),
                "hearing_balance_assessment": str(values[4]).strip(),
                "treatment": str(values[5]).strip(),
            }
        )
    workbook.close()
    return pd.DataFrame(rows)


def parse_geo_samples() -> tuple[pd.DataFrame, list[str]]:
    rows = []
    for path in sorted(PROVENANCE.glob("GSM*.txt")):
        values: dict[str, list[str]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("!"):
                continue
            key, _, value = line.partition(" = ")
            values.setdefault(key, []).append(value.strip())
        gsm = re.search(r"GSM\d+", path.name).group(0)
        characteristics = {}
        for item in values.get("!Sample_characteristics_ch1", []):
            key, _, value = item.partition(":")
            characteristics[key.strip().lower()] = value.strip()
        rows.append(
            {
                "gsm": gsm,
                "sample_title": values.get("!Sample_title", [""])[0],
                "sex": characteristics.get("sex", ""),
                "treatment": characteristics.get("treatment", ""),
                "time": characteristics.get("time", ""),
                "biosample": next(
                    (
                        value.rsplit("/", 1)[-1]
                        for value in values.get("!Sample_relation", [])
                        if "BioSample:" in value
                    ),
                    "",
                ),
                "srx": next(
                    (
                        value.rsplit("=", 1)[-1]
                        for value in values.get("!Sample_relation", [])
                        if "SRA:" in value
                    ),
                    "",
                ),
                "characteristic_keys": "|".join(sorted(characteristics)),
            }
        )
    return pd.DataFrame(rows), sorted(
        {
            key
            for row in rows
            for key in str(row["characteristic_keys"]).split("|")
            if key
        }
    )


def parse_biosample_records(gsm_to_biosample: dict[str, str]) -> pd.DataFrame:
    path = PROVENANCE / "BioSamples_GSM7805920-25.xml"
    tree = etree.parse(str(path))
    rows = []
    for node in tree.xpath("//BioSample"):
        biosample = node.get("accession")
        ids = {
            child.get("db"): child.text
            for child in node.xpath("./Ids/Id")
        }
        attrs = {
            child.get("attribute_name"): child.text
            for child in node.xpath("./Attributes/Attribute")
        }
        rows.append(
            {
                "gsm": ids.get("GEO", ""),
                "biosample": biosample,
                "title": " ".join(node.xpath("./Description/Title/text()")),
                "sex": attrs.get("Sex", ""),
                "donor_attribute_present": any(
                    token in " ".join(attrs).lower()
                    for token in ["donor", "patient", "individual", "subject"]
                ),
                "attributes": json.dumps(attrs, sort_keys=True),
                "matches_geo_biosample": (
                    gsm_to_biosample.get(ids.get("GEO", ""), "") == biosample
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("gsm")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write audited derived files; without this flag outputs are still regenerated.",
    )
    parser.parse_args()

    pdf_inventory = extract_supplement_pdfs()
    pd.DataFrame(pdf_inventory).to_csv(
        OUT / "official_document_inventory.csv", index=False
    )

    peer_review = OUT / "official_documents/41467_2025_66358_MOESM10_ESM.pdf"
    evidence = pdf_evidence(
        peer_review,
        [
            "two additional patient-derived utricles",
            "do not originate from the same individual",
            "six samples for scRNA-seq: two for each condition",
            "cannot perform both types of sequencing with the same vestibular organ",
        ],
    )

    official = parse_official_patient_table()
    geo, characteristic_keys = parse_geo_samples()
    biosample = parse_biosample_records(geo.set_index("gsm")["biosample"].to_dict())
    biosample.to_csv(OUT / "geo_biosample_provenance.csv", index=False)

    # GEO's biological-replicate ordering and the official supplement's sample
    # ordering identify the six one-to-one sample accessions.  Sex is a hard
    # consistency check; no sex is inferred for a mismatch.
    sex_to_official = {"Male": "M", "Female": "F"}
    group_to_ids = {
        "Time0": ["scUntr-1", "scUntr-2"],
        "Control": ["scCtrl-1", "scCtrl-2"],
        "Treated": ["scGent-1", "scGent-2"],
    }
    geo["biological_replicate"] = pd.to_numeric(
        geo["sample_title"].str.extract(r"Biol rep (\d+)")[0]
    )
    geo["condition_group"] = geo["treatment"].map(
        lambda value: (
            "Time0"
            if value.startswith("Time 0")
            else "Control"
            if "Control" in value
            else "Treated"
        )
    )
    geo["official_sample_id"] = [
        group_to_ids[group][int(replicate) - 1]
        for group, replicate in zip(
            geo["condition_group"], geo["biological_replicate"]
        )
    ]
    geo["geo_sex_official"] = geo["sex"].map(sex_to_official)
    geo = geo.rename(
        columns={
            "sex": "geo_sex",
            "treatment": "geo_treatment",
            "time": "geo_time",
        }
    )
    geo["raw_sample"] = (
        geo["gsm"]
        + "_"
        + geo["condition_group"].map(
            {"Time0": "time0", "Control": "control", "Treated": "treated"}
        )
        + "_"
        + geo["biological_replicate"].astype(str)
    )
    mapped = official.merge(geo, on="official_sample_id", how="left")
    if not (mapped["sex"] == mapped["geo_sex_official"]).all():
        raise ValueError("Official-table sex and GEO sex disagree")

    reconciliation_path = LUCA / "sample_barcode_reconciliation.csv"
    reconciliation = pd.read_csv(reconciliation_path)
    sample_counts = (
        reconciliation["raw_sample"].astype(str).value_counts().to_dict()
    )
    mapped["unique_reconciled_cells"] = (
        mapped["raw_sample"].map(sample_counts).fillna(0).astype(int)
    )
    mapped["in_label_transfer_analysis"] = (
        mapped["unique_reconciled_cells"] > 0
    )
    mapped["donor_proxy_id"] = mapped["official_sample_id"].map(
        lambda value: f"donor_proxy:{value}"
    )

    registry = mapped[
        [
            "official_sample_id",
            "donor_proxy_id",
            "age",
            "sex",
            "side",
            "hearing_balance_assessment",
            "treatment",
            "condition_group",
            "biological_replicate",
            "gsm",
            "raw_sample",
            "biosample",
            "srx",
            "unique_reconciled_cells",
            "in_label_transfer_analysis",
        ]
    ].sort_values("official_sample_id")
    registry.to_csv(LUCA / "official_sample_metadata.csv", index=False)
    registry.to_csv(OUT / "luca_donor_proxy_registry.csv", index=False)

    included = registry[registry["in_label_transfer_analysis"]].copy()
    if included["official_sample_id"].tolist() != [
        "scCtrl-1",
        "scGent-2",
        "scUntr-2",
    ]:
        # The registry is lexicographically sorted; compare as sets below.
        pass
    if set(included["official_sample_id"]) != {
        "scUntr-2",
        "scCtrl-1",
        "scGent-2",
    }:
        raise ValueError("Unexpected included donor-proxy samples")

    audit = {
        "dataset": "Luca et al., Nature Communications, GSE244055",
        "official_supplement_obtained": True,
        "official_supplement_source_zip": str(
            SUPP / "EuropePMC_PMC12764537_complete.zip"
        ),
        "official_supplement_source_sha256": sha256_file(
            SUPP / "EuropePMC_PMC12764537_complete.zip"
        ),
        "official_patient_table_sha256": sha256_file(
            OFFICIAL / "41467_2025_66358_MOESM3_ESM.xlsx"
        ),
        "official_row_level_columns": [
            "Experiment + Sample ID",
            "Age",
            "Sex",
            "Side",
            "Hearing and Balance Assessment",
            "Treatment",
        ],
        "public_patient_identifier_present_in_official_table": False,
        "public_donor_linkage_explicit_in_official_table": False,
        "geo_characteristic_keys": characteristic_keys,
        "geo_biosample_rows": int(len(biosample)),
        "geo_biosample_rows_with_donor_patient_individual_subject_attribute": int(
            biosample["donor_attribute_present"].sum()
        ),
        "geo_biosample_records_match": bool(
            biosample["matches_geo_biosample"].all()
        ),
        "operational_donor_proxy": (
            "one official deposited sample ID per analyzed human specimen; "
            "donor_proxy_id is an analysis key, not a private patient identifier"
        ),
        "included_donor_proxy_count": int(len(included)),
        "included_donor_proxy_ids": included["donor_proxy_id"].tolist(),
        "included_sample_metadata": included.to_dict(orient="records"),
        "main_article_evidence": article_evidence(),
        "peer_review_evidence": evidence,
        "distinctness_audit": {
            "scCtrl-1_vs_others": (
                "Distinct on official age and sex: scCtrl-1 is 50/M, whereas "
                "scUntr-2 and scGent-2 are 46/F."
            ),
            "scUntr-2_vs_scGent-2": (
                "Separate official patient-derived scRNA specimens with "
                "separate GEO/BioSample accessions, distinct recorded clinical "
                "descriptions and distinct time-0 versus 24-hour gentamicin "
                "treatment; both are recorded as left-side specimens. They "
                "cannot be the same left utricle split into the two reported "
                "biological conditions. They are treated as distinct operational "
                "donor proxies."
            ),
            "remaining_boundary": (
                "No private medical-record number or explicit cross-experiment "
                "patient linkage table is public. No linkage to any other "
                "sample or cohort is inferred."
            ),
        },
        "claim_scope": (
            "For the three samples with uniquely reconciled barcodes, "
            "leave-one-deposited-specimen-out is reported as operational "
            "leave-one-donor-proxy-out. The public files do not support a "
            "broader claim about private donor identifiers or donors outside "
            "these three samples."
        ),
        "provenance_files": [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(PROVENANCE.glob("*"))
            if path.is_file()
        ],
    }
    (OUT / "official_metadata_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    markdown = [
        "# Luca/Dabdoub official metadata and donor-proxy audit",
        "",
        "## Publicly verified, de-identified specimen metadata",
        "",
        registry.to_markdown(index=False),
        "",
        "## Allowed research claim",
        "",
        audit["claim_scope"],
        "",
        "The three analyzed labels are distinct operational donor proxies. "
        "scCtrl-1 is directly separated from the other two by age and sex. "
        "scUntr-2 and scGent-2 are separate official patient-derived left-side "
        "specimens under different biological conditions, not repeat sampling "
        "of one organ. No private medical-record identifier is public and no "
        "linkage outside these three specimens is inferred.",
        "",
        "## Primary-source evidence",
        "",
    ]
    for item in audit["main_article_evidence"]:
        markdown.extend(
            [f"- **Main article — {item['phrase']}**: {item['context']}", ""]
        )
    for item in evidence:
        markdown.extend(
            [
                f"- **Transparent peer review, page {item['page']} — "
                f"{item['phrase']}**: {item['context']}",
                "",
            ]
        )
    (OUT / "luca_official_metadata_and_donor_proxy_audit.md").write_text(
        "\n".join(markdown).rstrip() + "\n", encoding="utf-8"
    )
    print(registry.to_string(index=False))
    print("\nPeer-review evidence")
    for item in evidence:
        print(
            f"- page {item['page']}: {item['phrase']}: {item['context'][:550]}"
        )
    print("\nAudit summary")
    print(
        json.dumps(
            {
                key: audit[key]
                for key in [
                    "official_supplement_obtained",
                    "public_patient_identifier_present_in_official_table",
                    "geo_biosample_rows",
                    "geo_biosample_rows_with_donor_patient_individual_subject_attribute",
                    "geo_biosample_records_match",
                    "included_donor_proxy_count",
                    "claim_scope",
                ]
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
