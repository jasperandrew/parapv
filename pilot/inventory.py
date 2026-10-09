"""Private candidate extraction from the suspect PV workbook.

The workbook is used only to identify bare PV forms with multiple distinct source
sense rows. Definitions, examples, source labels, and sense text are never emitted.
The resulting candidates are triage metadata, not lexical gold or distributable data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import common as C

WORKBOOK = C.PROJECT_DIR / "data" / "ALL PVS (with definitions).xlsx"
OUTPUT = C.DATA_DIR / "suspect_xlsx_multisense_candidates.json"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _shared_strings(book):
    root = ET.fromstring(book.read("xl/sharedStrings.xml"))
    return ["".join(t.text or "" for t in item.iter(f"{NS}t"))
            for item in root.findall(f"{NS}si")]


def _sheet_path(book, sheet_name):
    workbook = ET.fromstring(book.read("xl/workbook.xml"))
    for sheet in workbook.findall(f"{NS}sheets/{NS}sheet"):
        if sheet.attrib["name"] == sheet_name:
            rel_id = sheet.attrib[f"{REL_NS}id"]
            break
    else:
        raise ValueError(f"Sheet not found: {sheet_name}")
    rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    for rel in rels:
        if rel.attrib["Id"] == rel_id:
            return "xl/" + rel.attrib["Target"]
    raise ValueError(f"Workbook relationship not found: {rel_id}")


def _cell_value(cell, strings):
    value = cell.find(f"{NS}v")
    if value is None:
        return ""
    if cell.attrib.get("t") == "s":
        return strings[int(value.text)]
    return value.text or ""


def extract(workbook=WORKBOOK, output=OUTPUT):
    """Write only bare PV forms plus a non-authoritative source sense count."""
    with ZipFile(workbook) as book:
        strings = _shared_strings(book)
        root = ET.fromstring(book.read(_sheet_path(book, "ALL-IN-ONE")))
    rows = root.findall(f"{NS}sheetData/{NS}row")
    header = {}
    senses_by_pv = defaultdict(set)
    for index, row in enumerate(rows):
        values = {}
        for cell in row.findall(f"{NS}c"):
            column = re.match(r"[A-Z]+", cell.attrib["r"]).group(0)
            values[column] = _cell_value(cell, strings)
        if index == 0:
            header = {name: column for column, name in values.items()}
            if not {"PV", "Sense"} <= set(header):
                raise ValueError(f"Expected PV and Sense columns; found {sorted(header)}")
            continue
        # The source sometimes appends a row-level sense number to the bare form
        # (for example, `come out 2`). It is an identifier, not part of the PV.
        pv = re.sub(r"\s+\d+$", "", " ".join(values.get(header["PV"], "").lower().split()))
        sense = values.get(header["Sense"], "").strip()
        if pv and sense:
            senses_by_pv[pv].add(sense)

    candidates = [{"pv": pv, "source_sense_count": len(senses)}
                  for pv, senses in sorted(senses_by_pv.items()) if len(senses) >= 2]
    payload = {
        "source_status": "suspect-provenance candidate index only; not lexical gold",
        "usage": "GUM retrieval prioritization only; independently validate every retained pair",
        "workbook_filename": workbook.name,
        "workbook_sha256": hashlib.sha256(workbook.read_bytes()).hexdigest(),
        "source_sheet": "ALL-IN-ONE",
        "definitions_or_examples_retained": False,
        "candidate_count": len(candidates),
        "candidates": candidates,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {len(candidates)} bare-PV candidates -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract bare multi-sense PV candidates from suspect XLSX.")
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    extract(args.workbook, args.output)
