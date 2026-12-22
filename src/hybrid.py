"""Corpus-wide BM25, query variants and reciprocal rank fusion."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from heapq import nlargest
from math import log1p
import re

STOP = set(
    """wat the and for that this with from what when where which who whom whose why
how are was were is be been being have has had does did can could should would will
about into than then also your our their there my me you an option options feature
features please list down just mean give show name tell enumerate identify all every
to of in on at by or as if it""".split()
)

_ORDINALS = {
    "first": "1",
    "1st": "1",
    "second": "2",
    "2nd": "2",
    "third": "3",
    "3rd": "3",
    "fourth": "4",
    "4th": "4",
    "fifth": "5",
    "5th": "5",
    "sixth": "6",
    "6th": "6",
    "seventh": "7",
    "7th": "7",
    "eighth": "8",
    "8th": "8",
    "ninth": "9",
    "9th": "9",
    "tenth": "10",
    "10th": "10",
}


def terms(text):
    return [
        w for w in re.findall(r"\w+", text.casefold()) if w not in STOP and (len(w) > 1 or w.isdigit())
    ]


def _closest_corpus_term(word, postings):
    """Find a high-frequency single-typo correction present in the indexed corpus."""
    if not postings or len(word) < 3 or word.isdigit():
        return None
    own_df = len(postings.get(word, ()))
    best_cand = None
    best_key = (0.0, 0)
    for cand, hits in postings.items():
        if cand == word or not cand.isalpha() or abs(len(cand) - len(word)) > 1:
            continue
        df = len(hits)
        sing_df = len(postings.get(cand[:-1], ())) if cand.endswith("s") and len(cand) >= 4 else 0
        eff_df = max(df, sing_df)
        # Rare document terms (names, headings) may appear on only one page.
        # Require a close match for these and preserve valid indexed words.
        rare = eff_df < 5
        if own_df or (rare and len(word) < 5):
            continue
        if word[0] != cand[0] and word[-1] != cand[-1]:
            continue
        ratio = SequenceMatcher(None, word, cand).ratio()
        key = (round(ratio, 3), eff_df)
        if ratio >= (0.8 if rare or len(word) >= 5 else 0.66) and key > best_key:
            best_key = key
            best_cand = cand
    return best_cand


def _singular_variant(word, postings):
    """Return a corpus-present singular form for plural nouns (e.g. 'laws' -> 'law')."""
    if not postings or len(word) < 4 or not word.endswith("s"):
        return None
    for cand in (word[:-1], word[:-2] if word.endswith("es") else ""):
        if cand and len(cand) >= 3 and len(postings.get(cand, ())) >= 5:
            return cand
    return None


def rewrite(query, postings=None):
    """Remove conversational framing, expand ordinals/synonyms, and fix corpus typos."""
    words = terms(query)
    variants = {
        "monitor": "tracking",
        "track": "tracking",
        "record": "logging",
        "notify": "reminder",
        "remind": "reminder",
        "manage": "management",
    }
    extra = []
    for w in words:
        if w in variants:
            extra.append(variants[w])
        if w in _ORDINALS:
            extra.append(_ORDINALS[w])
        if postings is not None:
            corr = _closest_corpus_term(w, postings)
            if corr:
                extra.append(corr)
                sing = _singular_variant(corr, postings)
                if sing:
                    extra.append(sing)
            else:
                sing = _singular_variant(w, postings)
                if sing:
                    extra.append(sing)
    expanded = list(dict.fromkeys(words + extra))
    return " ".join(expanded) if (len(words) >= 2 or extra) else query


_COMMON_TWO_LETTER = frozenset(
    {
        "ai",
        "am",
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "go",
        "he",
        "hi",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "on",
        "or",
        "so",
        "to",
        "up",
        "us",
        "vs",
        "we",
    }
)


def canonical_query(query, postings=None):
    """
    Build a cleaned search query that substitutes ordinals ('first' -> '1') and
    likely typos ('low' -> 'law') without keeping noisy typos in the dense query.
    """
    words = terms(query)
    if not words:
        return query
    cleaned = []
    changed = False
    for w in words:
        if w in _ORDINALS:
            cleaned.append(_ORDINALS[w])
            changed = True
            continue
        if len(w) == 2 and not w.isdigit() and w not in _COMMON_TWO_LETTER:
            changed = True
            continue
        if postings is not None:
            corr = _closest_corpus_term(w, postings)
            if corr:
                cleaned.append(corr)
                sing = _singular_variant(corr, postings)
                if sing:
                    cleaned.append(sing)
                changed = True
                continue
            sing = _singular_variant(w, postings)
            if sing:
                cleaned.append(w)
                cleaned.append(sing)
                changed = True
                continue
        cleaned.append(w)
    if not changed or not cleaned:
        return query
    return " ".join(dict.fromkeys(cleaned))


class BM25:
    def __init__(self, chunks):
        self.postings = defaultdict(list)
        self.lengths = []
        self._texts = []
        for i, chunk in enumerate(chunks):
            self._texts.append(chunk["text"].casefold())
            tokens = terms(chunk["text"])
            self.lengths.append(len(tokens))
            for word, tf in Counter(tokens).items():
                self.postings[word].append((i, tf))
        self.avg = sum(self.lengths) / max(1, len(chunks)) or 1

    def search(self, query, limit):
        q_terms = list(dict.fromkeys(terms(query)))
        if not q_terms:
            return []
        scores = defaultdict(float)
        matched_counts = defaultdict(int)
        for word in q_terms:
            matches = self.postings.get(word, ())
            idf = log1p((len(self.lengths) - len(matches) + 0.5) / (len(matches) + 0.5))
            for i, tf in matches:
                scores[i] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * self.lengths[i] / self.avg))
                matched_counts[i] += 1

        # Reward multi-term query coverage and exact adjacent bigrams (e.g., "law 1", "law 2").
        if len(q_terms) >= 2:
            bigram_patterns = [
                re.compile(r"\b" + re.escape(a) + r"(?:\s+|[:.-])" + re.escape(b) + r"\b")
                for a in q_terms[:12]
                for b in q_terms[:12]
                if a != b
            ]
            for i in list(scores):
                coverage = matched_counts[i] / len(q_terms)
                scores[i] *= 0.4 + 0.6 * coverage
                txt = self._texts[i]
                if any(pat.search(txt) for pat in bigram_patterns):
                    scores[i] *= 3.0
        return nlargest(limit, scores.items(), key=lambda pair: pair[1])


def fuse(rankings, k=60):
    if k < 1:
        raise ValueError("RRF constant must be positive")
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (k + rank)
    return scores


@lru_cache(maxsize=1)
def load_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)


def rerank_hits(model, query, hits):
    scores = model.predict([(query, h["text"]) for h in hits], batch_size=16, show_progress_bar=False)
    for hit, score in zip(hits, scores, strict=True):
        hit["rerank_score"] = float(score)
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
