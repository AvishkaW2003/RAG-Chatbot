"""Corpus-wide BM25, query variants and reciprocal rank fusion."""
from collections import Counter, defaultdict
from functools import lru_cache
from heapq import nlargest
from math import log1p
import re

STOP = set("""the and for that this with from what when where which who whom whose why
how are was were is be been being have has had does did can could should would will
about into than then also your our their there my me you an option options feature
features please""".split())


def terms(text):
    return [w for w in re.findall(r"\w+", text.casefold()) if w not in STOP and len(w) > 1]


def rewrite(query):
    """Remove conversational framing and expand common action words for search only."""
    words = terms(query)
    variants = {"monitor": "tracking", "track": "tracking", "record": "logging",
                "notify": "reminder", "remind": "reminder", "manage": "management"}
    expanded = list(dict.fromkeys(words + [variants[w] for w in words if w in variants]))
    return " ".join(expanded) if len(words) >= 2 else query


class BM25:
    def __init__(self, chunks):
        self.postings = defaultdict(list)
        self.lengths = []
        for i, chunk in enumerate(chunks):
            tokens = terms(chunk["text"])
            self.lengths.append(len(tokens))
            for word, tf in Counter(tokens).items():
                self.postings[word].append((i, tf))
        self.avg = sum(self.lengths) / max(1, len(chunks)) or 1

    def search(self, query, limit):
        scores = defaultdict(float)
        for word in dict.fromkeys(terms(query)):
            matches = self.postings.get(word, ())
            idf = log1p((len(self.lengths) - len(matches) + .5) / (len(matches) + .5))
            for i, tf in matches:
                scores[i] += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * self.lengths[i] / self.avg))
        return nlargest(limit, scores.items(), key=lambda pair: pair[1])


def fuse(rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (60 + rank)
    return scores


@lru_cache(maxsize=1)
def load_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)


def rerank_hits(model, query, hits):
    scores = model.predict([(query, h["text"]) for h in hits], show_progress_bar=False)
    for hit, score in zip(hits, scores, strict=True):
        hit["rerank_score"] = float(score)
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
