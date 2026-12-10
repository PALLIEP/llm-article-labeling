from collections import Counter
import math
import re
import unicodedata


_WORD = re.compile(r"[^\W_]+(?:[.-][^\W_]+)*", re.UNICODE)
_STOP = set("a an and are as at be by for from in is it of on or that the their to was were with".split())


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("–", "-").replace("−", "-")
    tokens = []
    for match in _WORD.finditer(text):
        token = match.group()
        if token not in _STOP:
            tokens.append(token)
            if "-" in token:
                tokens.extend(token.split("-"))
    return tokens


def rank_blocks(paper, query):
    frequencies = []
    id_counts = Counter()
    query_terms = sorted(set(tokenize(query)))
    for block in paper.blocks:
        terms = tokenize(" ".join(block.get(key, "") for key in ("text", "section", "label")))
        counts = Counter(terms)
        frequencies.append((len(terms), counts))
        id_counts.update(counts.keys())

    total = len(frequencies)
    mean_length = max(1, sum(size for size, _ in frequencies) / total)
    weighted_terms = {
        term: math.log1p((total - id_counts[term] + 0.5) / (id_counts[term] + 0.5))
        for term in query_terms
    }
    ranked = []
    for index, (length, counts) in enumerate(frequencies):
        normalization = 1.2 * (0.25 + 0.75 * length / mean_length)
        score = 0.0
        for term, weight in weighted_terms.items():
            count = counts[term]
            if count:
                score += weight * 2.2 * count / (count + normalization)
        ranked.append((index, score))
    ranked.sort(key=lambda hit: (-hit[1], hit[0]))
    return [(paper.blocks[index], score) for index, score in ranked]
