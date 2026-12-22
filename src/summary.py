"""Extractive section reductions. Each output keeps its original page citation."""

from collections import defaultdict, Counter
import re
from src.answering import balanced
from src.hybrid import terms


def section_excerpts(chunks, budget, question):
    # Partition by parent heading and document, then bound each map operation.
    groups = defaultdict(list)
    for chunk in chunks:
        groups[chunk["document_id"], chunk.get("section_id", chunk["page"])].append(chunk)
    focus = set(terms(question))
    candidates = []
    for group in groups.values():
        for offset in range(0, len(group), 12):
            batch = group[offset : offset + 12]
            sentences = [
                (s, c) for c in batch for s in re.split(r"(?<=[.!?])\s+|\n+", c["text"]) if s.strip()
            ]
            if not sentences:
                continue
            counts = Counter(t for s, _ in sentences for t in set(terms(s)))

            def score(pair):
                vocab = set(terms(pair[0]))
                return (len(focus & vocab), sum(counts[t] for t in vocab) / max(5, len(vocab)))

            text, c = max(sentences, key=score)
            candidates.append(dict(c, text=text[:420], shortened=True))
    # A second reduction samples across all sections rather than a leading prefix.
    capacity = max(1, budget // 780)
    return balanced(candidates)[:capacity]
