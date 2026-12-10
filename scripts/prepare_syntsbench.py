"""Build a machine-readable corpus for SynTSBench (NeurIPS 2025 D&B) from the PDF.

Usage (from the repository root):
    python scripts/prepare_syntsbench.py --debug      # print every table reconstruction
    python scripts/prepare_syntsbench.py              # write data/papers/SYNTSBENCH_2025.json

Design notes
------------
* Word extraction uses x_tolerance=1.5 (the PDF writes words almost flush, so the
  default 3pt merges them) and y_tolerance=1.0 (dense table rows are ~2.5pt apart).
* Prose is everything set at body size (>= 9.5pt); tables are the small-type
  blocks that follow a "Table N:" caption. Figure internals are dropped; each
  figure caption is kept and gets an explicit limitation note instead of
  invented content.
* Table bodies are rebuilt with column anchors taken from the header line, so
  every data row keeps the same number of cells as the header.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import pdfplumber

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import ROOT
from src.validation import validate_record

PAPER_ID = "SYNTSBENCH_2025"
TITLE = ("SynTSBench: Rethinking Temporal Pattern Learning in Deep Learning "
         "Models for Time Series")
AUTHORS = ["Qitai Tan", "Yiyun Chen", "Mo Li", "Ruiwen Gu", "Yilin Su", "Xiao-Ping Zhang"]
YEAR = 2025
SOURCE = ("https://dl.acm.org/doi/10.52202/085713-4860")
PDF_SHA256 = "91dd546fec48f0d82f510d243d3f611fbf0410aedbdf07d702e6f45eb750f9b0"
DOC_DOI = "10.52202/085713-4860"
PDF_NAME = f"{PAPER_ID}.pdf"
OUT_NAME = f"{PAPER_ID}.json"

# The NeurIPS paper checklist (pp. 14-20) is a form filled in by the authors, not
# part of the scientific text; it is excluded and documented in the README.
SKIP_PAGES = set(range(14, 21))

CAPTION = re.compile(r"^(Table|Figure)\s*(\d+)\s*[:.]")
CID = re.compile(r"\(cid:\d+\)")
PAGE_NUMBER = re.compile(r"^\d{1,3}$")
METRICS = {"MSE", "MAE", "MSE_Obs", "MSE_True", "MS-SSIM", "RMSE", "SpecDiv", "CRPSS"}
SUBSCRIPTS = {"Obs", "True", "anomaly", "noise", "clean", "shift"}
BODY_SIZE = 9.5
HEADING_SIZE = 11.5


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = CID.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def insert_scripts(lines, words):
    """Put subscripts back into the body line they belong to (MSE_Obs -> "MSE Obs")."""
    for word in sorted(words, key=lambda w: w["x0"]):
        centre = (word["top"] + word["bottom"]) / 2
        for line in lines:
            if line["top"] - 2 <= centre <= line["bottom"] + 2:
                line["words"].append(word)
                line["words"].sort(key=lambda w: w["x0"])
                line["text"] = clean(" ".join(w["text"] for w in line["words"]))
                line["x1"] = max(line["x1"], word["x1"])
                break
    return lines


def page_words(page):
    return page.extract_words(
        x_tolerance=1.5, y_tolerance=1.0, keep_blank_chars=False,
        extra_attrs=["size", "fontname"],
    )


def line_buckets(words, tolerance=1.2):
    """Group words into visual lines, keeping document order."""
    buckets = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if buckets and abs(word["top"] - buckets[-1]["top"]) <= tolerance:
            buckets[-1]["words"].append(word)
        else:
            buckets.append({"top": word["top"], "words": [word]})
    for bucket in buckets:
        bucket["words"].sort(key=lambda w: w["x0"])
        bucket["text"] = clean(" ".join(w["text"] for w in bucket["words"]))
        bucket["size"] = max(w["size"] for w in bucket["words"])
        bucket["x0"] = bucket["words"][0]["x0"]
        bucket["x1"] = max(w["x1"] for w in bucket["words"])
        bucket["bottom"] = max(w["bottom"] for w in bucket["words"])
    return buckets


def split_columns(buckets, page_width=612.0):
    """Split two-column lines and keep genuinely full-width lines (title, abstract) whole."""
    middle = page_width / 2
    left, right, full = [], [], []

    def add(target, words, bucket):
        target.append({
            "top": bucket["top"], "bottom": bucket["bottom"], "words": words,
            "text": clean(" ".join(w["text"] for w in words)),
            "size": max(w["size"] for w in words),
            "x0": words[0]["x0"], "x1": max(w["x1"] for w in words),
        })

    for bucket in buckets:
        words = bucket["words"]
        straddle = None
        for index in range(len(words) - 1):
            if words[index]["x1"] < middle < words[index + 1]["x0"]:
                gap = words[index + 1]["x0"] - words[index]["x1"]
                if gap >= 8:
                    straddle = index
                break
        if straddle is not None:
            add(left, words[: straddle + 1], bucket)
            add(right, words[straddle + 1:], bucket)
        elif bucket["x0"] < middle - 30 and bucket["x1"] > middle + 30:
            full.append(bucket)
        elif (words[0]["x0"] + words[-1]["x1"]) / 2 >= middle:
            add(right, words, bucket)
        else:
            add(left, words, bucket)
    return left, right, full


def cluster_blocks(lines, base_gap=14.0):
    """Merge consecutive lines of one column into paragraphs."""
    blocks = []
    for line in lines:
        new_block = (
            not blocks
            or line["size"] >= HEADING_SIZE
            or blocks[-1]["size"] >= HEADING_SIZE
            or abs(line["size"] - blocks[-1]["size"]) > 0.6
            or line["top"] - blocks[-1]["bottom"] > base_gap
            or CAPTION.match(line["text"])
            or CAPTION.match(blocks[-1]["parts"][0])
        )
        if new_block:
            blocks.append({
                "top": line["top"], "bottom": line["bottom"], "size": line["size"],
                "x0": line["x0"], "parts": [line["text"]],
            })
        else:
            blocks[-1]["parts"].append(line["text"])
            blocks[-1]["bottom"] = line["bottom"]
            blocks[-1]["x0"] = min(blocks[-1]["x0"], line["x0"])
    for block in blocks:
        block["text"] = clean(" ".join(block["parts"]))
        del block["parts"]
    return blocks


def merge_anchors(values, tolerance=6.0):
    anchors = []
    for value in sorted(values):
        if anchors and value - anchors[-1] <= tolerance:
            anchors[-1] = (anchors[-1] + value) / 2
        else:
            anchors.append(value)
    return anchors


def dedupe(words):
    """Drop glyphs the PDF renders twice (styling overlays) at the same spot."""
    kept = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        duplicate = any(
            other["text"] == word["text"]
            and abs(other["x0"] - word["x0"]) < 1.0
            and abs(other["top"] - word["top"]) < 1.6
            for other in kept[-12:]
        )
        if not duplicate:
            kept.append(word)
    return kept


def table_lines(words):
    lines = line_buckets(dedupe(words), tolerance=1.0)
    for line in lines:
        merged = []
        for word in line["words"]:
            if merged and merged[-1] == word["text"]:
                continue
            merged.append(word["text"])
        line["text"] = clean(" ".join(merged))
    return lines


def table_grid(words):
    """Rebuild a table: verbatim header lines plus data rows built on column anchors.

    Column anchors come from the busiest header line (the row of model names) and
    from header words that sit outside that line's horizontal span (row labels such
    as "SignalType" and the trailing "Optimal" column).
    """
    lines = table_lines(words)
    if not lines:
        return [], [], "empty"

    def numeric_share(line):
        return sum(1 for w in line["words"]
                   if re.fullmatch(r"[-в€’]?\d[\d.,eE+\-]*", w["text"])) / len(line["words"])

    header_end = 0
    for index, line in enumerate(lines[:6]):
        if numeric_share(line) > 0.4:
            break
        if index > 2 and len(line["words"]) <= 3:
            break
        header_end = index
    header_lines = lines[: header_end + 1]
    busiest = max(header_lines, key=lambda line: len(line["words"]))
    span = (min(w["x0"] for w in busiest["words"]), max(w["x1"] for w in busiest["words"]))
    anchors = [w["x0"] for w in busiest["words"]]
    others = [line for line in header_lines if line is not busiest]
    anchors += [w["x0"] for line in others for w in line["words"] if w["x1"] < span[0] + 2]
    anchors += [w["x0"] for line in others for w in line["words"] if w["x0"] > span[1] - 2]
    anchors = merge_anchors(anchors)
    if len(anchors) < 2:
        return [line["text"] for line in header_lines], [], "flat"
    bounds = [anchors[0] - 6] + [(a + b) / 2 for a, b in zip(anchors, anchors[1:])] + [10_000]

    def cells(line):
        buckets = [[] for _ in anchors]
        for word in line["words"]:
            centre = (word["x0"] + word["x1"]) / 2
            index = max(0, bisect.bisect_right(bounds, centre) - 1)
            buckets[min(index, len(anchors) - 1)].append(word["text"])
        return [clean(" ".join(cell)) for cell in buckets]

    body = lines[header_end + 1:]
    parsed = [(line["top"], cells(line)) for line in body]

    def numeric(cell):
        return bool(re.fullmatch(r"[-−]?\d[\d.,eE+\-]*", cell))

    numeric_rows = [(top, row) for top, row in parsed if any(numeric(c) for c in row)]
    # Labels set as a subscript ("MSE_Obs") land one line below the row they belong to,
    # and group labels ("-10dB", "point-anomaly-1pct") are centred between two rows.
    labels = []
    for top, row in parsed:
        if any(numeric(c) for c in row):
            continue
        filled = [c for c in row if c]
        if not filled:
            continue
        group = next((c for c in filled if c not in SUBSCRIPTS), None)
        token = next((c for c in filled if c in SUBSCRIPTS), None)
        if token:
            above = [(row_top, cells_) for row_top, cells_ in numeric_rows
                     if 0 < top - row_top <= 4.5]
            if above:
                row_top, cells_ = min(above, key=lambda item: top - item[0])
                index = next((i for i, c in enumerate(cells_) if c), None)
                if index is not None:
                    cells_[index] = f"{cells_[index]}_{token}"
        if group:
            labels.append((top, group))

    def nearest_label(top):
        """A vertically centred row label sits between the metric rows it covers."""
        best, distance = "", 1e9
        for label_top, text in labels:
            gap = abs(label_top - top)
            if gap < distance and gap <= 14:
                best, distance = text, gap
        return best

    rows = []
    for top, row in numeric_rows:
        if row[0] and any(row[1:]):
            if row[0] in METRICS:
                rows.append({"label": nearest_label(top), "cells": row})
            else:
                rows.append({"label": row[0], "cells": row[1:]})
        elif any(row[1:]):
            rows.append({"label": nearest_label(top), "cells": row[1:]})
    return [line["text"] for line in header_lines], rows, "grouped" if labels else "flat"


def format_table(header, rows):
    lines = list(header)
    for row in rows:
        cells = [row["label"]] + [cell for cell in row["cells"] if cell]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def layout_text(page, words):
    """Keep the visual grid of a table whose cells are wrapped prose."""
    left = min(w["x0"] for w in words) - 2
    right = max(w["x1"] for w in words) + 2
    top = min(w["top"] for w in words) - 2
    bottom = max(w["bottom"] for w in words) + 2
    text = page.crop((left, top, right, bottom)).extract_text(
        layout=True, x_tolerance=1.5, y_tolerance=1.0
    ) or ""
    lines = []
    for line in text.splitlines():
        line = re.sub(r" {3,}", " | ", line.strip())
        if line.strip(" |"):
            lines.append(line)
    return "\n".join(lines)


def extract_page(page, debug=False):
    """Return paragraphs as (rank, top, block) items ordered like the printed page.

    rank -1 = full-width block at the top, 0 = left column, 1 = right column,
    rank 2 = full-width block at the bottom. Full-width lines (title, wide
    captions) are never cut in half.
    """
    words = dedupe(page_words(page))
    big_lines = line_buckets([w for w in words if w["size"] >= BODY_SIZE])
    captions = [line for line in big_lines if CAPTION.match(line["text"])]

    tables, boxes = [], []
    for caption in captions:
        label, number = CAPTION.match(caption["text"]).groups()
        if label != "Table":
            continue
        body = sorted((w for w in words if w["size"] < BODY_SIZE and w["top"] > caption["bottom"] - 1),
                      key=lambda w: w["top"])
        selected, last_bottom = [], caption["bottom"]
        for word in body:
            if selected and word["top"] - last_bottom > 15:
                break
            selected.append(word)
            last_bottom = max(last_bottom, word["bottom"])
        if len(selected) < 10:
            continue
        boxes.append((min(w["x0"] for w in selected) - 2, min(w["top"] for w in selected) - 1,
                      max(w["x1"] for w in selected) + 2, max(w["bottom"] for w in selected) + 1))
        numeric = sum(1 for w in selected if re.fullmatch(r"[-в€’]?\d[\d.,eE+\-]*", w["text"]))
        short = sum(1 for w in selected if len(w["text"]) <= 2)
        # Dense numeric tables are rebuilt as rows; prose-like tables (capability lists,
        # signal definitions) and symbol grids (tick-mark comparisons) keep their layout.
        if short / len(selected) > 0.30 or numeric / len(selected) < 0.15:
            text = layout_text(page, selected)
        else:
            header, rows, mode = table_grid(selected)
            text = format_table(header, rows)
        if debug:
            print(f"--- page {page.page_number} Table {number}: {len(selected)} words, "
                  f"numeric={numeric / len(selected):.2f}")
            print(text)
        tables.append({"top": min(w["top"] for w in selected), "label": f"Table {number}",
                       "text": text,
                       "rank": -1 if min(w["top"] for w in selected) < 0.45 * page.height else 2})

    def in_table(word):
        return any(x0 <= word["x0"] and word["x1"] <= x1 and top <= word["top"] and word["bottom"] <= bottom
                   for x0, top, x1, bottom in boxes)

    prose_lines = line_buckets([w for w in words if w["size"] >= BODY_SIZE])
    insert_scripts(prose_lines, [w for w in words
                                 if 6.0 <= w["size"] < BODY_SIZE and not in_table(w)])
    left, right, full = split_columns(prose_lines)
    two_column = bool(left) and bool(right) and len(full) < len(prose_lines) / 2
    split_at = 0.45 * page.height

    items = []
    if two_column:
        for block in cluster_blocks(left):
            items.append((0, block["top"], block))
        for block in cluster_blocks(right):
            items.append((1, block["top"], block))
        for block in cluster_blocks(full):
            items.append((2 if block["top"] > split_at else -1, block["top"], block))
    else:
        for block in cluster_blocks(prose_lines):
            items.append((0, block["top"], block))

    figures = set()
    for line in prose_lines:
        if line["text"].startswith(("Figure", "Fig.")):
            for number_ in re.findall(r"Figure\s*(\d+)\s*[:.]", line["text"]):
                figures.add(f"Figure {number_}")
    return items, tables, figures


def build(debug=False):
    pdf_path = ROOT / "data" / "papers" / PDF_NAME
    if not pdf_path.exists():
        raise SystemExit(f"Missing PDF: {pdf_path}")
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    if digest != PDF_SHA256:
        raise SystemExit(f"Unexpected PDF (sha256 {digest})")

    blocks = []
    section = "Front matter"
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            number = page.page_number
            if number in SKIP_PAGES:
                continue
            items, tables, figures = extract_page(page, debug=debug)
            sequence = 0
            events = [(rank, item["top"], 0, "para", item) for rank, _, item in items]
            events += [(table["rank"], table["top"], 1, "table", table) for table in tables]
            events.sort(key=lambda item: (item[0], item[1], item[2]))
            for _, _, _, kind, payload in events:
                sequence += 1
                bid = f"b{number:02d}{sequence:02d}"
                if kind == "table":
                    if not payload["text"].strip():
                        sequence -= 1
                        continue
                    blocks.append({"bid": bid, "kind": "table", "section": section,
                                   "page": number, "label": payload["label"],
                                   "text": payload["text"]})
                    continue
                line = payload
                if not line["text"] or PAGE_NUMBER.match(line["text"]):
                    sequence -= 1
                    continue
                if 11.0 <= line["size"] <= 14.5 and not CAPTION.match(line["text"]):
                    section = line["text"]
                    blocks.append({"bid": bid, "kind": "heading", "section": section,
                                   "page": number, "text": line["text"]})
                    continue
                if line["size"] > 14.5:
                    blocks.append({"bid": bid, "kind": "heading", "section": section,
                                   "page": number, "text": line["text"]})
                    continue
                block = {"bid": bid, "kind": "text", "section": section,
                         "page": number, "text": line["text"]}
                if CAPTION.match(line["text"]):
                    label, number_ = CAPTION.match(line["text"]).groups()
                    block["kind"] = "caption"
                    block["label"] = f"{label} {number_}"
                blocks.append(block)
            for label in sorted(figures):
                sequence += 1
                blocks.append({
                    "bid": f"b{number:02d}{sequence:02d}", "kind": "other", "page": number,
                    "section": section, "label": label,
                    "text": (f"[{label}: the figure is a plotted image; numeric values are not "
                             f"digitised in this corpus. Read the caption block for the described "
                             f"trend and the PDF page {number} for exact curves.]"),
                })
    return blocks


def main():
    parser = argparse.ArgumentParser(description="Rebuild the SynTSBench corpus from the PDF")
    parser.add_argument("--debug", action="store_true", help="print table reconstructions")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "papers" / OUT_NAME)
    args = parser.parse_args()
    blocks = build(debug=args.debug)
    paper = {
        "paper_id": PAPER_ID,
        "title": TITLE,
        "source": {"url": SOURCE, "doi": DOC_DOI, "authors": AUTHORS, "year": YEAR},
        "blocks": blocks,
    }
    validate_record("paper", paper)
    args.output.write_text(json.dumps(paper, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    kinds = {}
    for block in blocks:
        kinds[block["kind"]] = kinds.get(block["kind"], 0) + 1
    print(f"{len(blocks)} blocks, {sum(len(b['text']) for b in blocks)} chars, kinds={kinds}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()


