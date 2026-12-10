import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation import read_jsonl, validator


def fraction(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def require_ids(rows, identifiers, name):
    by_id = {row["instance_id"]: row for row in rows}
    missing = identifiers - by_id.keys()
    extra = by_id.keys() - identifiers
    if missing or extra:
        raise ValueError(f"{name}: missing={sorted(missing)}, extra={sorted(extra)}")
    return by_id


def compare(gold_rows, pred_rows, corrected_rows=None):
    if not gold_rows:
        raise ValueError("Gold file contains no independently agreed annotations")
    for row in gold_rows:
        if (row["method"] != "final" or row["review_status"] not in {"agreed", "resolved"}
                or not row["reviewer_id"] or row["reviewer_id"] == row["annotator_id"]):
            raise ValueError(f"{row['instance_id']}: gold annotation is not independently agreed")
    identifiers = {row["instance_id"] for row in gold_rows}
    pred = require_ids(pred_rows, identifiers, "predictions")
    verdicts = validator("prediction").schema["properties"]["verdict"]["enum"]
    confusion = {actual: Counter({label: 0 for label in verdicts}) for actual in verdicts}
    hit = predicted = expected = exact = correct = 0
    cases = []
    for gold in gold_rows:
        row = pred[gold["instance_id"]]
        actual, guess = gold["verdict"], row["verdict"]
        confusion[actual][guess] += 1
        expected_ids = set(gold["supporting_eids"])
        predicted_ids = set(row["predicted_eids"])
        hit += len(expected_ids & predicted_ids)
        expected += len(expected_ids)
        predicted += len(predicted_ids)
        exact += expected_ids == predicted_ids
        correct += actual == guess
        if actual != guess or expected_ids != predicted_ids:
            cases.append({
                "instance_id": row["instance_id"], "gold_verdict": actual,
                "predicted_verdict": guess, "missing_ids": sorted(expected_ids - predicted_ids),
                "extra_ids": sorted(predicted_ids - expected_ids),
                "model_rationale": row["rationale_short"], "gold_rationale": gold["rationale"],
            })

    f1 = []
    for label in verdicts:
        true_positive = confusion[label][label]
        total = sum(confusion[label].values()) + sum(confusion[c][label] for c in verdicts)
        if total:
            f1.append(2 * true_positive / total)
    result = {
        "accuracy": fraction(correct, len(gold_rows)),
        "evidence_precision_micro": fraction(hit, predicted),
        "evidence_recall_micro": fraction(hit, expected),
        "evidence_exact_match": fraction(exact, len(gold_rows)),
        "confusion_matrix_gold_by_predicted": confusion,
        "macro_f1_present_labels": sum(f1) / len(f1) if f1 else None,
        "different_cases": cases,
    }
    if corrected_rows is not None:
        corrected = require_ids(corrected_rows, identifiers, "corrections")
        minutes = sum(row["human_minutes"] for row in corrected_rows)
        result["human_review"] = {
            "verdict_changes": sum(pred[i]["verdict"] != corrected[i]["verdict"] for i in identifiers),
            "evidence_changes": sum(set(pred[i]["predicted_eids"]) !=
                                    set(corrected[i]["supporting_eids"]) for i in identifiers),
            "human_minutes_total": minutes,
            "human_minutes_per_claim": minutes / len(identifiers),
        }
    return result


def robustness(gold_rows, original_rows, variants, manifest, input_rows):
    if not gold_rows or not manifest:
        raise ValueError("Robustness requires agreed gold and a non-empty manifest")
    compare(gold_rows, original_rows)
    gold = {row["instance_id"]: row["verdict"] for row in gold_rows}
    original = {row["instance_id"]: row for row in original_rows}
    variant_ids = {row["variant_instance_id"] for row in manifest}
    variant_predictions = require_ids(variants, variant_ids, "robustness predictions")
    require_ids(input_rows, variant_ids, "robustness inputs")
    results = {}
    pair_types = {}
    for line in manifest:
        source_id = line["source_instance_id"]
        alternative = line["variant_instance_id"]
        kind = line["transformation"]
        if not (line.get("semantic_equivalence_checked") is True and line.get("checked_by")):
            raise ValueError(f"{alternative}: semantic equivalence must be checked by a participant")
        if source_id not in gold or kind not in {"claim_paraphrase", "article_format"}:
            raise ValueError(f"{alternative}: invalid source or transformation")
        seen = pair_types.setdefault(source_id, set())
        if kind in seen:
            raise ValueError(f"{source_id}: duplicate {kind} variant")
        seen.add(kind)
        initial, changed = original[source_id], variant_predictions[alternative]
        results.setdefault(kind, []).append({
            "source_instance_id": source_id, "variant_instance_id": alternative,
            "original_verdict": initial["verdict"], "variant_verdict": changed["verdict"],
            "gold": gold[source_id],
            "verdict_stable": initial["verdict"] == changed["verdict"],
            "evidence_stable": set(initial["predicted_eids"]) == set(changed["predicted_eids"]),
            "original_eids": initial["predicted_eids"], "variant_eids": changed["predicted_eids"],
            "original_rationale": initial["rationale_short"],
            "variant_rationale": changed["rationale_short"],
        })
    if any(len(kinds) != 2 for kinds in pair_types.values()):
        raise ValueError("Each source claim needs both robustness variants")
    return {
        "distinct_claims": len(pair_types), "meets_team_minimum": len(pair_types) >= 8,
        "by_transformation": {
            kind: {
                "verdict_stability": fraction(sum(row["verdict_stable"] for row in rows), len(rows)),
                "evidence_stability": fraction(sum(row["evidence_stable"] for row in rows), len(rows)),
                "accuracy_original": fraction(sum(row["original_verdict"] == row["gold"] for row in rows), len(rows)),
                "accuracy_variant": fraction(sum(row["variant_verdict"] == row["gold"] for row in rows), len(rows)),
                "cases": rows,
            }
            for kind, rows in results.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Score evidence, verdicts and robustness")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", required=True, help="Primary predictions, including original claims")
    parser.add_argument("--corrected")
    parser.add_argument("--manifest")
    parser.add_argument("--variants")
    parser.add_argument("--variant-input")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        gold = read_jsonl(args.gold, "annotation")
        pred = read_jsonl(args.pred, "prediction")
        if any((args.manifest, args.variants, args.variant_input)):
            if not all((args.manifest, args.variants, args.variant_input)):
                raise ValueError("Use --manifest, --variants and --variant-input together")
            result = robustness(
                gold, pred, read_jsonl(args.variants, "prediction"),
                read_jsonl(args.manifest, unique_key="variant_instance_id"),
                read_jsonl(args.variant_input, "input"),
            )
        else:
            corrected = read_jsonl(args.corrected, "annotation") if args.corrected else None
            result = compare(gold, pred, corrected)
        output = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(output + "\n", encoding="utf-8")
        print(output)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
