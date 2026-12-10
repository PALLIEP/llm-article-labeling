"""Make meaning-preserving variants of the six ChaosBench claims."""
import argparse
import json
from pathlib import Path
import sys
import textwrap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import ROOT, paper_for, resolve_paper
from src.validation import read_jsonl, validate_record, write_jsonl


PARAPHRASES = {
    "chaosbench_01": "At global scale, ChaosBench evaluates 124 target variables and reaches a 44-day forecast horizon.",
    "chaosbench_02": "For forecasts more than 15 days ahead, climatology outperforms most of the evaluated physics-based deterministic control forecasts in ChaosBench.",
    "chaosbench_03": "For the time-averaged spectral divergence reported in Figure 6, the data-driven forecasts generally score worse than physics-based forecasts, with NCEP excepted from the overall comparison.",
    "chaosbench_04": "As forecasts are made further ahead, the tested physics-based models generally show a lower ratio of ensemble RMSE to deterministic RMSE.",
    "chaosbench_05": "For t-850 at day 44, direct ViT/ClimaX has a lower RMSE than each of PanguWeather, GraphCast and FourCastNetV2, at 3.56 K versus 5.85 K, 5.87 K and 5.11 K, respectively.",
    "chaosbench_06": "In the ChaosBench ensemble comparison, ECMWF leads on CRPSS versus ERA5 climatology. Its predictive range is roughly 15–20 days, after which the score tends toward zero.",
}
ARTICLE_PATH = "data/robustness/papers/CHAOSBENCH_2024_format.json"


def copy_format(source, destination):
    paper = json.loads(resolve_paper(source).read_text(encoding="utf-8-sig"))
    changed = False
    for block in paper["blocks"]:
        original = block["text"]
        formatted_lines = []
        for line in original.splitlines():
            if block["kind"] == "table":
                formatted_lines.append(line.replace(" | ", "    |    "))
            else:
                formatted_lines.extend(textwrap.wrap(
                    line, width=52, break_long_words=False, break_on_hyphens=False,
                ))
        reflowed = "\n".join(formatted_lines)
        if original.split() != reflowed.split():
            raise ValueError(f"{block['bid']}: formatting has changed tokens")
        changed |= original != reflowed
        block["text"] = reflowed
    if not changed:
        raise ValueError("Formatting transformation had no effect")
    validate_record("paper", paper)
    target = ROOT / destination
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(input_path, directory):
    originals = [row for row in read_jsonl(input_path, "input")
                 if row["instance_id"] in PARAPHRASES]
    if len(originals) != len(PARAPHRASES):
        raise ValueError("The six original ChaosBench claims are required")
    for row in originals:
        paper_for(row)
    variant_path = directory / "inputs.jsonl"
    manifest_path = directory / "manifest.jsonl"
    old_variants = {row["instance_id"]: row for row in read_jsonl(variant_path, "input")}
    old_manifest = {row["variant_instance_id"]: row
                    for row in read_jsonl(manifest_path, unique_key="variant_instance_id")}
    copy_format(originals[0]["article_path"], ARTICLE_PATH)
    for row in originals:
        identifier = row["instance_id"]
        paraphrase = {**row["claim"], "text": PARAPHRASES[identifier]}
        for transformation, variant in (
            ("claim_paraphrase", {**row, "claim": paraphrase}),
            ("article_format", {**row, "article_path": ARTICLE_PATH}),
        ):
            variant_id = f"{identifier}_{transformation}"
            variant["instance_id"] = variant_id
            validate_record("input", variant)
            if variant != old_variants.get(variant_id) or variant_id not in old_manifest:
                old_manifest[variant_id] = {
                    "source_instance_id": identifier, "variant_instance_id": variant_id,
                    "transformation": transformation, "semantic_equivalence_checked": False,
                    "checked_by": None,
                }
            old_variants[variant_id] = variant
    write_jsonl(variant_path, old_variants.values())
    write_jsonl(manifest_path, old_manifest.values())
    print("Prepared two variants for each of the six ChaosBench claims.")


def confirm(directory, identifier, reviewer):
    path = directory / "manifest.jsonl"
    rows = read_jsonl(path, unique_key="variant_instance_id")
    for row in rows:
        if row["variant_instance_id"] == identifier:
            row["checked_by"] = reviewer
            row["semantic_equivalence_checked"] = True
            write_jsonl(path, rows)
            print(f"Recorded equivalence confirmation for {identifier}")
            return
    raise ValueError(f"Unknown variant_instance_id: {identifier}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/submission/inputs.jsonl")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/robustness")
    parser.add_argument("--confirm", metavar="VARIANT_ID")
    parser.add_argument("--reviewer")
    args = parser.parse_args()
    if bool(args.confirm) != bool(args.reviewer):
        parser.error("--confirm and --reviewer must be supplied together")
    try:
        if args.confirm:
            confirm(args.data_dir, args.confirm, args.reviewer)
        else:
            prepare(args.input, args.data_dir)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
