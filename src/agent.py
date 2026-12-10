import json

from src.baseline import prompt_for
from src.paper_loader import pack_context
from src.retrieval import rank_blocks


def label(client, record, paper, budget, top_k, self_check=True):
    identifier = record["instance_id"]
    text = record["claim"]["text"]
    ranking = rank_blocks(paper, text)
    blocks = pack_context(
        [block for block, _ in ranking[:top_k]], budget
    )
    preliminary, request = client.ask(
        identifier,
        prompt_for(text, blocks, "Verify the claim, citing the strongest available evidence."),
        blocks,
    )
    log = {
        "total_blocks": len(ranking),
        "retrieval": [
            {"bid": block["bid"], "score": round(score, 6)} for block, score in ranking
        ],
        "verification_ids": [block["bid"] for block in blocks],
        "preliminary": preliminary,
        "requests": [request],
    }
    if not self_check:
        return preliminary, log

    cited = set(preliminary["predicted_eids"])
    priority = [block for block in blocks if block["bid"] in cited]
    ids = {block["bid"] for block in blocks}
    alternatives = [block for block, _ in ranking if block["bid"] not in ids][:3]
    needed = [block for block in blocks if block["bid"] not in cited]
    review_blocks = pack_context(priority + alternatives + needed, budget)
    previous = json.dumps(preliminary, ensure_ascii=False)
    instruction = (
        "Independently audit the draft below. Recheck the cited passages, literal numbers, "
        "units, scope and comparison direction. Look for exceptions in the additional blocks. "
        "Revise incorrect references or verdicts. Return the final verdict and a rationale "
        "explaining why the available evidence supports that decision.\n"
        f"Draft under review: {previous}"
    )
    final, request = client.ask(
        identifier, prompt_for(text, review_blocks, instruction), review_blocks,
    )
    log["self_check"] = {
        "context_ids": [block["bid"] for block in review_blocks],
        "verdict_changed": preliminary["verdict"] != final["verdict"],
        "evidence_changed": cited != set(final["predicted_eids"]),
        "final": final,
    }
    log["requests"].append(request)
    return final, log
