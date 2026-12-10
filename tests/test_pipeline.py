from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.score import compare, robustness
from src import agent, baseline
from src.paper_loader import Paper, paper_for
from src.retrieval import rank_blocks
from src.validation import read_jsonl, validate_evidence, write_jsonl


class SimulatedClient:
    def __init__(self):
        self.requests = []

    def ask(self, instance_id, prompt, blocks):
        self.requests.append((prompt, blocks))
        return {
            "instance_id": instance_id, "verdict": "warranted", "confidence": 0.8,
            "predicted_eids": [blocks[0]["bid"]], "issue_tags": [],
            "rationale_short": "Fixture response for this test only.",
        }, {"model": "fixture"}


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.paper = Paper("test", "Test", (
            {"bid": "b01", "kind": "text", "text": "Bicycles and walking."},
            {"bid": "b02", "kind": "table", "text": "Forecast day 44 | GraphCast RMSE 5.87."},
            {"bid": "b03", "kind": "text", "text": "GraphCast is a weather model."},
        ))
        self.record = {
            "instance_id": "claim", "paper_id": "test", "article_path": "unused.json",
            "claim": {"text": "GraphCast RMSE on day 44 is 5.87.",
                      "source_location": "HIDDEN_HUMAN_LOCATOR"},
        }

    def test_baseline_and_agent_run_different_numbers_of_stages(self):
        client = SimulatedClient()
        result, log = baseline.label(client, self.record, self.paper, 2000)
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(log["context_strategy"], "full_article")
        self.assertEqual(log["context_ids"], ["b01", "b02", "b03"])
        self.assertNotIn("HIDDEN_HUMAN_LOCATOR", client.requests[0][0])
        client = SimulatedClient()
        result, log = agent.label(client, self.record, self.paper, 2000, 1)
        self.assertEqual(len(client.requests), 2)
        self.assertEqual(log["verification_ids"], ["b02"])
        self.assertEqual(result["predicted_eids"], ["b02"])
        self.assertEqual(len(log["retrieval"]), 3)
        self.assertIn("b03", log["self_check"]["context_ids"])
        self.assertNotIn("HIDDEN_HUMAN_LOCATOR", client.requests[1][0])

    def test_bm25_and_reference_validation(self):
        ranked = rank_blocks(self.paper, self.record["claim"]["text"])
        self.assertEqual(ranked[0][0]["bid"], "b02")
        with self.assertRaisesRegex(ValueError, "unknown predicted_eids"):
            validate_evidence("prediction", {
                "instance_id": "claim", "predicted_eids": ["missing"], "verdict": "warranted",
            }, self.paper.block_ids)

    def test_replacing_jsonl_is_atomic_and_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "rows.jsonl"
            original = {"instance_id": "a"}
            write_jsonl(file, [original])
            with self.assertRaises(TypeError):
                write_jsonl(file, [original, {"instance_id": {"not serializable"}}])
            self.assertEqual(read_jsonl(file), [original])
            write_jsonl(file, [original, original])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_jsonl(file)

    def test_duplicate_set_members_preserve_the_original_ollama_response(self):
        raw = json.dumps({
            "verdict": "warranted", "confidence": 0.9,
            "predicted_eids": ["b02", "b02"], "issue_tags": ["other", "other"],
            "rationale_short": "This fixture checks serialization only.",
        })
        response = BytesIO(json.dumps({"message": {"content": raw}}).encode())
        client = baseline.Ollama("fixture", "127.0.0.1:11434", 4096, 42, 1)
        with patch("src.baseline.urlopen", return_value=response):
            record, trace = client.ask("claim", "fixture", [self.paper.blocks[1]])
        self.assertEqual(record["predicted_eids"], ["b02"])
        self.assertEqual(record["issue_tags"], ["other"])
        self.assertEqual(trace["raw_content"], raw)
        self.assertEqual(trace["normalized_set_fields"], ["predicted_eids", "issue_tags"])

    def test_example_scoring_and_robustness(self):
        gold = [{
            "instance_id": "claim", "method": "final", "review_status": "agreed",
            "annotator_id": "a", "reviewer_id": "b", "supporting_eids": ["b02"],
            "verdict": "warranted", "rationale": "Gold rationale",
        }]
        prediction, _ = agent.label(SimulatedClient(), self.record, self.paper, 2000, 1)
        metrics = compare(gold, [prediction])
        self.assertEqual(metrics["accuracy"]["value"], 1)
        self.assertEqual(metrics["evidence_recall_micro"]["numerator"], 1)
        cases = {kind: f"claim_{i}" for i, kind in enumerate(("claim_paraphrase", "article_format"))}
        manifest = [{
            "source_instance_id": "claim", "variant_instance_id": identifier,
            "transformation": kind, "semantic_equivalence_checked": True, "checked_by": "b",
        } for kind, identifier in cases.items()]
        predictions = [{**prediction, "instance_id": i} for i in cases.values()]
        inputs = [{**self.record, "instance_id": i} for i in cases.values()]
        metrics = robustness(gold, [prediction], predictions, manifest, inputs)
        self.assertFalse(metrics["meets_team_minimum"])
        self.assertEqual(metrics["by_transformation"]["article_format"]["verdict_stability"]["value"], 1)


if __name__ == "__main__":
    unittest.main()
