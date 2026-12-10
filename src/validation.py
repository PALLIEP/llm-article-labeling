from functools import lru_cache
import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator

from src.paper_loader import ROOT


SCHEMAS = {
    "paper": "paper",
    "input": "claim_input",
    "prediction": "prediction",
    "annotation": "student_annotation",
    "review": "review",
}


@lru_cache(maxsize=None)
def validator(kind):
    path = ROOT / "schemas" / f"{SCHEMAS[kind]}.schema.json"
    return Draft202012Validator(json.loads(path.read_text(encoding="utf-8-sig")))


def require_finite(record):
    if isinstance(record, float) and not math.isfinite(record):
        raise ValueError("Non-finite number in JSON")
    if isinstance(record, dict):
        for value in record.values():
            require_finite(value)
    if isinstance(record, list):
        for value in record:
            require_finite(value)


def validate_record(kind, record):
    require_finite(record)
    error = next(validator(kind).iter_errors(record), None)
    if error is not None:
        key = ".".join(str(part) for part in error.absolute_path) or "(root)"
        raise ValueError(f"{kind} {key}: {error.message}")
    if kind == "paper":
        bids = [block["bid"] for block in record["blocks"]]
        if len(set(bids)) != len(bids):
            raise ValueError("Duplicate article block IDs")


def read_jsonl(path, kind=None, unique_key="instance_id"):
    records = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as file:
        for index, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Expected a JSON object")
                if kind:
                    validate_record(kind, record)
                if unique_key:
                    identifier = record[unique_key]
                    if identifier in seen:
                        raise ValueError(f"Duplicate {unique_key}: {identifier}")
                    seen.add(identifier)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{index}: {error}") from error
            records.append(record)
    return records


def write_jsonl(path, records):
    from os import replace
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_evidence(kind, record, allowed_ids):
    field = {
        "prediction": "predicted_eids",
        "annotation": "supporting_eids",
        "review": "suggested_eids",
    }[kind]
    evidence = set(record.get(field, []))
    invalid = evidence - set(allowed_ids)
    if invalid:
        raise ValueError(f"{record['instance_id']}: unknown {field} {sorted(invalid)}")
    if kind != "review" and record["verdict"] != "insufficient" and not evidence:
        raise ValueError(f"{record['instance_id']}: verdict requires evidence")
