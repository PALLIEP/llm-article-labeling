import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import paper_for
from src.validation import read_jsonl, validate_evidence, write_jsonl


ARTIFACTS = {
    "manual": "annotation",
    "llm_raw": "prediction",
    "llm_corrected": "annotation",
    "agent_raw": "prediction",
    "agent_corrected": "annotation",
    "reviews": "review",
    "final_annotations": "annotation",
}


def check(directory):
    items = read_jsonl(directory / "inputs.jsonl", "input")
    if not items:
        raise ValueError("inputs.jsonl is empty")
    papers = {item["instance_id"]: paper_for(item) for item in items}
    counts = Counter(paper.paper_id for paper in papers.values())
    sources = read_jsonl(directory / "paper_sources.jsonl", unique_key="paper_id")
    sources_by_id = {source["paper_id"]: source for source in sources}
    errors = []
    for paper_id, count in counts.items():
        if count < 6:
            errors.append(f"{paper_id}: {count}/6 claims")
        source = sources_by_id.get(paper_id, {})
        missing = [key for key in ("title", "authors", "source", "year", "version")
                   if not source.get(key)]
        if missing:
            errors.append(f"{paper_id}: missing paper metadata {', '.join(missing)}")

    records_by_artifact = {}
    for stem, kind in ARTIFACTS.items():
        path = directory / f"{stem}.jsonl"
        rows = read_jsonl(path, kind) if path.exists() else []
        by_id = {row["instance_id"]: row for row in rows}
        records_by_artifact[stem] = by_id
        for identifier in sorted(papers.keys() - by_id.keys()):
            errors.append(f"{stem}: missing {identifier}")
        for identifier, row in by_id.items():
            paper = papers.get(identifier)
            if paper is None:
                errors.append(f"{stem}: unknown {identifier}")
                continue
            validate_evidence(kind, row, paper.block_ids)
            if kind == "annotation":
                method = "final" if stem == "final_annotations" else stem
                if row["method"] != method:
                    errors.append(f"{stem}: incorrect method for {identifier}")
                if stem == "manual" and row["changes_from_raw"]:
                    errors.append(f"{stem}: manual record has model corrections for {identifier}")
                if stem == "final_annotations" and (
                    row["review_status"] not in {"agreed", "resolved"}
                    or not row["reviewer_id"] or row["reviewer_id"] == row["annotator_id"]
                ):
                    errors.append(f"{stem}: final decision not independently approved for {identifier}")
            if kind == "review" and (row["author_id"] == row["reviewer_id"] or not row["source_checked"]):
                errors.append(f"{stem}: verification is not independent for {identifier}")

    for identifier in papers:
        review = records_by_artifact["reviews"].get(identifier)
        final = records_by_artifact["final_annotations"].get(identifier)
        manual = records_by_artifact["manual"].get(identifier)
        if review and manual and review["author_id"] != manual["annotator_id"]:
            errors.append(f"{identifier}: review author differs from manual annotator")
        if review and final and (
            review["reviewer_id"] != final["reviewer_id"]
            or review["author_id"] != final["annotator_id"]
            or (not review["agreed"] and final["review_status"] != "resolved")
        ):
            errors.append(f"{identifier}: final annotation does not match the independent review")
        for raw_type, corrected_type in (("llm_raw", "llm_corrected"),
                                         ("agent_raw", "agent_corrected")):
            raw = records_by_artifact[raw_type].get(identifier)
            corrected = records_by_artifact[corrected_type].get(identifier)
            if raw and corrected and not corrected["changes_from_raw"] and (
                raw["verdict"] != corrected["verdict"]
                or set(raw["predicted_eids"]) != set(corrected["supporting_eids"])
            ):
                errors.append(f"{identifier}: {corrected_type} did not record corrections")
    return len(items), errors


def enter_record(directory, stem):
    path = directory / f"{stem}.jsonl"
    kind = ARTIFACTS[stem]
    articles = {row["instance_id"]: paper_for(row)
                for row in read_jsonl(directory / "inputs.jsonl", "input")}
    print(f"Paste one {kind} object (single-line JSON):")
    record = json.loads(input())
    from src.validation import validate_record

    validate_record(kind, record)
    identifier = record["instance_id"]
    if identifier not in articles:
        raise ValueError(f"Unknown instance_id: {identifier}")
    validate_evidence(kind, record, articles[identifier].block_ids)
    rows = read_jsonl(path, kind) if path.exists() else []
    if any(row["instance_id"] == identifier for row in rows):
        raise ValueError(f"{path}: {identifier} already exists")
    write_jsonl(path, [*rows, record])
    print(f"Saved {identifier} to {path}")


def main():
    parser = argparse.ArgumentParser(description="Check individual or team submission artifacts")
    parser.add_argument("--data-dir", type=Path, default=Path("data/submission"))
    parser.add_argument("--enter", choices=("manual", "reviews", "llm_corrected",
                                             "agent_corrected", "final_annotations"))
    args = parser.parse_args()
    try:
        if args.enter:
            enter_record(args.data_dir, args.enter)
            return
        count, errors = check(args.data_dir)
        print(f"Claims: {count}")
        for error in errors:
            print(error)
        if errors:
            parser.exit(1, f"Submission incomplete: {len(errors)} issues\n")
        print("Submission artifacts complete")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
