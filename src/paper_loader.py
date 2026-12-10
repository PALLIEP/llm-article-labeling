from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve_paper(path):
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Article outside the project: {path}")
    return resolved


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    blocks: tuple

    @property
    def block_ids(self):
        return {block["bid"] for block in self.blocks}


@lru_cache(maxsize=32)
def load_paper(path):
    from src.validation import validate_record

    resolved = resolve_paper(path)
    with resolved.open(encoding="utf-8-sig") as file:
        data = json.load(file)
    validate_record("paper", data)
    return Paper(data["paper_id"], data["title"], tuple(data["blocks"]))


def paper_for(record):
    paper = load_paper(record["article_path"])
    if paper.paper_id != record["paper_id"]:
        raise ValueError(f"{record['instance_id']}: paper_id differs from the article")
    return paper


def render_block(block):
    location = " | ".join(
        str(block[key]) for key in ("section", "page", "label") if block.get(key)
    )
    return f"[{block['bid']}] {block['kind']} {location}\n{block['text']}"


def pack_context(candidates, max_chars):
    kept = []
    remaining = max_chars
    for block in candidates:
        cost = len(render_block(block)) + 2
        if cost <= remaining:
            kept.append(block)
            remaining -= cost
    if not kept:
        raise ValueError("No complete article block fits the configured context budget")
    return kept
