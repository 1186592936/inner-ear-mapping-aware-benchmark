"""Audit R-exported SVG text families and colors."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "outputs/r_figures_v1"
OUT = FIG_DIR / "qa/r_figure_style_audit.json"
TEXT = re.compile(r"<text\b[^>]*>(.*?)</text>")
STYLE = re.compile(r"style='([^']*)'")
FILL = re.compile(r"(?:^|;\s*)fill:\s*([^;]+)")
FAMILY = re.compile(r"font-family:\s*([^;]+)")


def main() -> None:
    rows = []
    bad = []
    colors = Counter()
    families = Counter()
    for svg in sorted(FIG_DIR.glob("*.svg")):
        if svg.name.endswith(".alignment.svg"):
            continue
        text = svg.read_text(encoding="utf-8")
        elements = TEXT.findall(text)
        for label in elements:
            full_match = re.search(
                r"<text\b([^>]*)>" + re.escape(label) + r"</text>", text
            )
            attrs = full_match.group(1) if full_match else ""
            style_match = STYLE.search(attrs)
            style = style_match.group(1) if style_match else ""
            fill_match = FILL.search(style)
            fill = fill_match.group(1).strip().upper() if fill_match else "#000000"
            family_match = FAMILY.search(style)
            family = family_match.group(1).strip() if family_match else ""
            colors[fill] += 1
            families[family] += 1
            if fill not in {"#000000", "#FFFFFF", "BLACK", "WHITE"}:
                bad.append({"svg": svg.name, "text": label, "fill": fill})
            if family.strip('"') not in {"Arial", ""}:
                bad.append({"svg": svg.name, "text": label, "family": family})
        rows.append({"svg": svg.name, "text_elements": len(elements)})
    result = {
        "figures": rows,
        "figure_count": len(rows),
        "text_fills": dict(colors),
        "text_families": dict(families),
        "disallowed_text_styles": bad,
        "status": "PASS" if len(rows) >= 13 and not bad else "FAIL",
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["status"] != "PASS":
        raise SystemExit("R figure text-style audit failed")


if __name__ == "__main__":
    main()
