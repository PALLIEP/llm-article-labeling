import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from uuid import uuid4

from src import agent, baseline
from src.paper_loader import paper_for
from src.validation import read_jsonl, validate_evidence, write_jsonl


def run(args):
    items = read_jsonl(args.input, "input")
    if not items:
        raise ValueError("Input file has no claims")
    articles = {item["instance_id"]: paper_for(item) for item in items}
    client = baseline.Ollama.from_env()
    predictions, logs = [], []
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    log_path = Path(args.log_dir) / f"{args.method}-{run_id}.jsonl"
    try:
        for item in items:
            identifier = item["instance_id"]
            start = time.perf_counter()
            paper = articles[identifier]
            print(f"{args.method}: {identifier}", flush=True)
            if args.method == "agent":
                result, log = agent.label(
                    client, item, paper, args.max_context_chars, args.top_k, not args.no_self_check
                )
            else:
                result, log = baseline.label(client, item, paper, args.max_context_chars)
            validate_evidence("prediction", result, paper.block_ids)
            predictions.append(result)
            logs.append({
                "instance_id": identifier, "method": args.method, "paper_id": paper.paper_id,
                "model": client.model, "temperature": 0, "seed": client.seed,
                "num_ctx": client.num_ctx, "max_context_chars": args.max_context_chars,
                "top_k": args.top_k if args.method == "agent" else None,
                "elapsed_seconds": round(time.perf_counter() - start, 3), **log,
            })
    except (ValueError, RuntimeError, OSError) as error:
        logs.append({"instance_id": identifier, "method": args.method, "error": str(error)})
        write_jsonl(log_path, logs)
        raise
    write_jsonl(log_path, logs)
    write_jsonl(args.output, predictions)
    print(f"{len(predictions)} predictions, {client.calls} LLM calls. Log: {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Check scientific claims against full papers")
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--max-context-chars", type=int, default=4200)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--no-self-check", action="store_true")
    args = parser.parse_args()
    if args.top_k < 1 or args.max_context_chars < 1000:
        parser.error("Use --top-k >= 1 and --max-context-chars >= 1000")
    if args.no_self_check and args.method != "agent":
        parser.error("--no-self-check applies only to the agent")
    try:
        run(args)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
