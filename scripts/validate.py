import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import paper_for
from src.validation import read_jsonl, validate_evidence, validate_record


def main():
    parser = argparse.ArgumentParser(description="Validate SciAudit JSON and JSONL files")
    parser.add_argument("--kind", choices=("paper", "input", "prediction", "annotation", "review"),
                        required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    try:
        if args.kind == "paper":
            validate_record("paper", json.loads(args.path.read_text(encoding="utf-8-sig")))
            count = 1
        else:
            rows = read_jsonl(args.path, args.kind)
            count = len(rows)
            if args.kind == "input":
                for row in rows:
                    paper_for(row)
            elif args.inputs:
                articles = {row["instance_id"]: paper_for(row)
                            for row in read_jsonl(args.inputs, "input")}
                for row in rows:
                    paper = articles.get(row["instance_id"])
                    if paper is None:
                        raise ValueError(f"Unknown instance_id: {row['instance_id']}")
                    validate_evidence(args.kind, row, paper.block_ids)
        print(f"OK: {count} {args.kind} records")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
