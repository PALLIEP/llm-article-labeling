"""Reproduce the local article corpus from the pinned NeurIPS proceedings PDF."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.request import urlopen

import pdfplumber

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import ROOT
from src.validation import validate_record


TITLE = "ChaosBench: A Multi-Channel, Physics-Based Benchmark for Subseasonal-to-Seasonal Climate Prediction"
PAPER_ID = "CHAOSBENCH_2024"
PAPER_URL = (
    "https://proceedings.neurips.cc/paper_files/paper/2024/file/"
    "4d3684dd7926754b48bc6cd99a840232-Paper-Datasets_and_Benchmarks_Track.pdf"
)
PAPER_SHA256 = "cc9b8cc6e781ab49b4ec1dab376f57cccb25a6778d2db751e00f9d9768cb8415"
AUTHORS = ["Juan Nathaniel", "Yongquan Qu", "Tung Nguyen", "Sungduk Yu",
           "Julius Busecke", "Aditya Grover", "Pierre Gentine"]
DOI = "10.52202/079017-1386"

# Rectangles in PDF points for vector art and tables. Figure captions are
# extracted from their own text regions. Page 4 wraps prose around Figure 2.
ARTWORK_TOP = {
    2: (1, 184), 4: (3, 227), 6: (4, 491), 7: (5, 491),
    8: (6, 352), 9: (7, 351), 10: (8, 197),
}
FIGURES = {
    1: "Diagram: observations enter the data-driven model; physics-based and deterministic/"
       "probabilistic constraints are shown. Labels include 124 variables, 45 years, 44-day lead time.",
    2: "Diagram: atmosphere, cryosphere, ocean and terrestrial variables are coupled. "
       "Forecast generation includes initialization, data assimilation and numerical dynamics.",
    3: "Two panels: normalized 700-hPa humidity and its residual at days 1 and 44 with ClimaX; "
       "power spectrum versus wavenumber and forecast lead time.",
    4: "Nine panels plot RMSE, ACC and MS-SSIM against days ahead for t-850, z-500 and q-700. "
       "Lines: climatology, ECMWF, CMA, UKMO and NCEP. At long leads, the models' RMSE curves "
       "lie above the climatology line and the MS-SSIM curves below it. ACC approaches zero.",
    5: "Nine panels plot RMSE, ACC and MS-SSIM against days ahead for t-850, z-500 and q-700. "
       "Lines: climatology, PanguWeather, GraphCast and FourCastNetV2 where available.",
    6: "Bar plots compare time-averaged SpecDiv for t-850, z-500 and q-700. Most data-driven "
       "bars exceed the ECMWF, CMA and UKMO bars. NCEP is higher for t-850 and z-500, "
       "but lower than the data-driven models for q-700. FourCastNetV2 has no q-700 bar.",
    7: "The upper panels plot ensemble/deterministic RMSE; most curves decrease in the "
       "early lead times and then level off below 1. The lower panels plot ensemble/"
       "deterministic MS-SSIM. Panels cover t-850, z-500 and q-700 for four weather centers.",
    8: "CRPSS versus days ahead for ECMWF, CMA, UKMO and NCEP for t-850, z-500 and q-700. "
       "The ECMWF scores move from positive at short leads toward small values around zero "
       "at longer leads. The other ensembles generally have more negative scores at longer leads.",
}
EQUATIONS = {
    1: (5, 144, 182, "w(theta_i) = cos(theta_i) / (sum_a cos(theta_a) / |theta|)"),
    2: (5, 612, 650, "SpecDiv = sum_k S'(k) * log(S'(k) / predicted_S'(k))"),
    3: (5, 697, 721, "SpecRes = sqrt(E_k[(predicted_S'(k) - S'(k))^2])"),
}


def text_lines(page, box):
    return page.crop(box).extract_text_lines(
        return_chars=True, x_tolerance=0.8, y_tolerance=3,
    )


def clean(text):
    return unicodedata.normalize("NFC", text).replace("\u00ad", "").strip()


def table_one(page):
    header = "Dataset | Inputs | Targets | Lead (days) | Physics metrics | Probabilistic metrics | Spatial extent"
    rows = []
    for line in text_lines(page, (106, 183, 506, 249)):
        match = re.fullmatch(r"(.+?)\s+(\S+)\s+(\S+)\s+(\d+)\s+([✓✗])\s+([✓✗])\s+(.+)", line["text"])
        if not match:
            continue
        rows.append(" | ".join(match.groups()))
    if len(rows) != 5:
        raise ValueError(f"Expected 5 Table 1 rows, extracted {len(rows)}")
    return header + "\n" + "\n".join(rows)


def table_two(page):
    header = "Metric | Variable (unit) | Climatology | PanguWeather | GraphCast | FourCastNetV2 | ViT/ClimaX"
    rows = []
    for line in text_lines(page, (125, 510, 487, 625)):
        text = clean(line["text"])
        match = re.search(r"((?:t-850|z-500|q-700)\s*(?:\(.*?\))?)\s+((?:[\d.]+|-)\s+(?:[\d.]+|-)\s+(?:[\d.]+|-)\s+(?:[\d.]+|-)\s+(?:[\d.]+|-))$", text)
        if not match:
            continue
        metric = ("RMSE (lower better)", "MS-SSIM (higher better)", "SpecDiv (lower better)")[len(rows) // 3]
        rows.append(" | ".join([metric, match[1], *match[2].split()]))
    if len(rows) != 9:
        raise ValueError(f"Expected 9 Table 2 rows, extracted {len(rows)}")
    return ("Forecast lead time: 44 days. PanguWeather, GraphCast and FourCastNetV2 "
            "are autoregressive; ViT/ClimaX is direct.\n" + header + "\n" + "\n".join(rows))


def build(pdf_path):
    blocks = []
    section = "Front matter"
    counters = {}

    def add(page, kind, text, label=None):
        text = clean(text)
        if not text:
            return
        counters[page] = counters.get(page, 0) + 1
        block = {"bid": f"b{page:02d}{counters[page]:02d}", "page": page, "kind": kind,
                 "section": section, "text": text}
        if label:
            block["label"] = label
        blocks.append(block)

    def prose(page_number, page, box):
        nonlocal section
        paragraph = []
        previous_bottom = None

        def flush():
            if not paragraph:
                return
            text = paragraph[0]
            for line in paragraph[1:]:
                # Join typographic line-wrap hyphens without changing explicit signs or units.
                text += ("" if text.endswith("-") else " ") + line
            match = re.match(r"^(Figure|Table)\s+\d+:", text)
            kind = "caption" if match else "text"
            label = match.group().rstrip(":") if match else None
            add(page_number, kind, text, label)
            paragraph.clear()

        for line in text_lines(page, box):
            text = clean(line["text"])
            if not text:
                continue
            first = line["chars"][0]
            heading = (
                ("Medi" in first["fontname"] and first["size"] >= 9.5
                 and re.match(r"^\d(?:\.\d+)*\s+[A-Z]", text))
                or text in {"Abstract", "References", "Acknowledgments and Disclosure of Funding"}
            )
            if heading:
                flush()
                section = text
                add(page_number, "heading", text)
                previous_bottom = None
                continue
            if (previous_bottom is not None and line["top"] - previous_bottom > 4.5
                    or section == "References" and re.match(r"^\[\d+\]", text)
                    or re.match(r"^(Figure|Table)\s+\d+:", text)):
                flush()
            paragraph.append(text)
            previous_bottom = line["bottom"]
        flush()

    def figure(page, number):
        add(page, "other", "[Visual transcription; exact plotted values were not digitized.] "
            + FIGURES[number], f"Figure {number} panels")

    with pdfplumber.open(pdf_path) as document:
        if len(document.pages) != 15:
            raise ValueError("Unexpected number of pages in the pinned PDF")
        for page_number, page in enumerate(document.pages, 1):
            x0, x1, bottom = 105, 509, 731
            if page_number in ARTWORK_TOP:
                figure_number, top = ARTWORK_TOP[page_number]
                figure(page_number, figure_number)
            else:
                top = 69

            if page_number == 3:
                prose(page_number, page, (x0, top, x1, 117))
                add(page_number, "table", table_one(page), "Table 1")
                prose(page_number, page, (x0, 250, x1, bottom))
            elif page_number == 4:
                prose(page_number, page, (x0, 230, 320, 263))
                prose(page_number, page, (342, 227, x1, 263))
                prose(page_number, page, (x0, 266, x1, 389))
                prose(page_number, page, (x0, 389, 320, 645))
                figure(page_number, 2)
                prose(page_number, page, (324, 578, x1, 645))
                prose(page_number, page, (x0, 646, x1, bottom))
            elif page_number == 5:
                for number, (_, start, end, formula) in EQUATIONS.items():
                    prose(page_number, page, (x0, top, x1, start))
                    add(page_number, "other", formula, f"Equation {number}")
                    top = end
            elif page_number == 8:
                prose(page_number, page, (x0, top, x1, 479))
                add(page_number, "table", table_two(page), "Table 2")
                prose(page_number, page, (x0, 637, x1, bottom))
            else:
                prose(page_number, page, (x0, top, x1, bottom))

    paper = {
        "paper_id": PAPER_ID,
        "title": TITLE,
        "source": {"url": PAPER_URL, "doi": DOI, "authors": AUTHORS, "year": 2024},
        "blocks": blocks,
    }
    validate_record("paper", paper)
    return paper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT / "data/papers/CHAOSBENCH_2024.pdf")
    parser.add_argument("--output", type=Path, default=ROOT / "data/papers/CHAOSBENCH_2024.json")
    args = parser.parse_args()
    if not args.pdf.exists():
        args.pdf.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(PAPER_URL, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != PAPER_SHA256:
            parser.error("Downloaded PDF does not match the pinned NeurIPS version")
        args.pdf.write_bytes(payload)
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != PAPER_SHA256:
        parser.error("Supply the pinned official NeurIPS PDF; its SHA-256 differs")
    paper = build(args.pdf)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(paper['blocks'])} blocks, {len({b['page'] for b in paper['blocks']})} pages: {args.output}")


if __name__ == "__main__":
    main()
