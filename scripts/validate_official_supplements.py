"""Validate downloaded Springer Nature supplementary workbooks."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import zipfile

import openpyxl
import pandas as pd


KEYWORDS = {
    "cell",
    "cluster",
    "sample",
    "donor",
    "patient",
    "barcode",
    "condition",
    "celltype",
    "cell_type",
    "annotation",
}


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized(value: object) -> str:
    return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=pathlib.Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    inventory = []
    sheets = []
    for path in sorted(directory.glob("*.xlsx")):
        record = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "valid_xlsx_zip": False,
            "crc_failure": None,
            "sheet_count": 0,
        }
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                record["valid_xlsx_zip"] = True
                record["crc_failure"] = archive.testzip()
                record["zip_members"] = len(archive.infolist())
        if record["valid_xlsx_zip"] and record["crc_failure"] is None:
            workbook = openpyxl.load_workbook(
                path, read_only=True, data_only=True, keep_links=False
            )
            record["sheet_count"] = len(workbook.sheetnames)
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                preview_rows = []
                for index, row in enumerate(
                    sheet.iter_rows(min_row=1, max_row=6, values_only=True)
                ):
                    preview_rows.append(
                        [None if value is None else str(value)[:240] for value in row[:80]]
                    )
                    if index >= 5:
                        break
                header_tokens = {
                    normalized(value)
                    for row in preview_rows[:3]
                    for value in row
                    if value is not None
                }
                keyword_hits = sorted(
                    token
                    for token in header_tokens
                    if any(keyword in token for keyword in KEYWORDS)
                )
                sheets.append(
                    {
                        "file": path.name,
                        "sheet": sheet_name,
                        "max_row": sheet.max_row,
                        "max_column": sheet.max_column,
                        "keyword_hits": "|".join(keyword_hits),
                        "preview": preview_rows,
                    }
                )
            workbook.close()
        inventory.append(record)
    pd.DataFrame(inventory).to_csv(directory / "validation_inventory.csv", index=False)
    detail = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key != "preview"}
            for row in sheets
        ]
    )
    detail.to_csv(directory / "sheet_inventory.csv", index=False)
    (directory / "sheet_previews.json").write_text(
        json.dumps(sheets, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(inventory).to_string(index=False))
    print(detail.to_string(index=False))


if __name__ == "__main__":
    main()
