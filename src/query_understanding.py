"""Local routing. Only correct category labels when supported by scoped evidence."""

from dataclasses import dataclass
from difflib import get_close_matches
import re
from src.contents import number
from src.document_structure import KINDS
from src.answering import PAGE


@dataclass(frozen=True)
class Route:
    original: str
    normalized: str
    intent: str
    documents: tuple
    target: str
    count: int | None
    section: str
    exhaustive: bool
    strategy: str
    language: str
    clarification: str = ""
    entities: tuple = ()

    def __post_init__(self):
        if not self.original.strip() or self.strategy not in {
            "hybrid",
            "sections",
            "page",
            "split",
            "balanced",
            "structure",
            "abstain",
        }:
            raise ValueError("Invalid query route")
        if self.count is not None and self.count < 0:
            raise ValueError("Invalid requested count")


def route(query, mode, docs, history=None):
    q = query.casefold().strip(" ?!.")
    vocab = {r["kind"] for d in docs.values() for r in d["sections"] + d["claims"]}
    present = vocab.copy()
    vocab.update(KINDS.split("|"))
    labels = {k + "s": k for k in vocab} | {k: k for k in vocab}
    fixes = {"documnt": "document", "wat": "what", "explane": "explain", "thrd": "third"}
    words = re.findall(r"[\w.]+", q)
    ask = ""
    for i, w in enumerate(words):
        if w in fixes:
            words[i] = fixes[w]
        elif w == "al" and i and words[i - 1] in ("show", "list"):
            words[i] = "all"
        elif (
            w in ("low", "lows")
            and "law" in present
            and (
                i + 1 == len(words)
                or words[i + 1] in ("in", "of", "from", "number", "no", "please", "are", "does", "mean")
                or words[i + 1].isdigit()
            )
        ):
            words[i] = w.replace("o", "a")
        elif w not in labels and len(w) >= 5 and not w.endswith(".pdf"):
            matches = get_close_matches(w, labels, n=2, cutoff=0.84)
            if matches and w not in (
                "first",
                "every",
                "their",
                "about",
                "these",
                "those",
                "other",
                "where",
                "there",
            ):
                if len(matches) > 1 and matches[0].rstrip("s") != matches[1].rstrip("s"):
                    ask = "Which category do you mean? " + " or ".join(matches)
                else:
                    words[i] = matches[0]
    q = " ".join(words)
    counting = bool(re.search(r"\b(how many|count|number of|total of)\b", q))
    listing = mode == "list" or bool(
        re.search(r"\b(list|enumerate|show all|remaining|all the|every)\b", q)
    )
    hit = re.search(rf"\b({KINDS})(s)?\b", q)
    kind = hit[1] if hit else ""
    before = q[: hit.start()].split() if hit else []
    after = q[hit.end() :].split() if hit else []
    if after and after[0] in ("no", "number"):
        after.pop(0)
    n = next(
        (
            v
            for part in (before[-2:], after[:2], before[-1:], after[:1])
            if part and (v := number(part)) is not None
        ),
        None,
    )
    if hit and hit[2] and re.search(r"\b(first|last)\s+\d+\b", q):
        listing = True
    if hit and hit[2] and (q == hit[0] or (n and str(n) in before and "what" in before)):
        listing = True
    if (
        history
        and (not kind or kind == "item" or "next section" in q)
        and re.search(r"\b(one|item|ones|remaining|next|it|them|entries)\b", q)
    ):
        prev = next(
            (m for m in reversed(history) if m.get("role") == "assistant" and m.get("route")), None
        )
        if prev and set(prev["route"]["documents"]) == set(docs):
            old = prev["route"]
            kind = old["target"]
            n = n or next((v for w in words if (v := number([w]))), None)
            if old["section"] and old["section"].isdigit() and not listing and n is None:
                n = int(old["section"]) + int("next" in words)
            if "remaining" in words:
                n = None
    strategy = "hybrid"
    intent = {
        "page": "PAGE_LOOKUP",
        "comparison": "COMPARISON",
        "summary": "SUMMARY",
        "followup": "FOLLOW_UP",
    }.get(mode, "FACT_LOOKUP")
    section = ""
    if mode == "page":
        section, strategy = PAGE.search(query)[1], "page"
    elif re.match(r"^(?:what is the weather (?:today|now)|tell me a joke|what time is it)$", q):
        intent, strategy = "OUT_OF_SCOPE", "abstain"
    elif mode == "comparison":
        strategy = "balanced"
    elif counting or listing:
        intent, strategy = ("COUNT" if counting else "ENUMERATION"), "structure"
        if (
            len(docs) > 1
            and kind
            and sum(any(s["kind"] == kind for s in d["sections"]) for d in docs.values()) > 1
        ):
            ask = "Which PDF should I use? Include its filename."
    elif kind and (n or (after and re.fullmatch(r"\d+(?:\.\d+)+", after[0]))):
        intent, section, strategy = "SECTION_LOOKUP", str(n), "structure"
        if after and re.fullmatch(r"\d+(?:\.\d+)+", after[0]):
            section = after[0]
    elif mode == "summary":
        strategy = "sections"
    elif re.search(r"\b(is there|can i|support|option|feature)\b", q):
        intent = "FEATURE_LOOKUP"
    elif q.startswith(("what is", "define", "meaning of")):
        intent = "DEFINITION"
    if re.search(r"\?\s+\w", query) and strategy == "hybrid":
        intent, strategy = "MULTI_PART", "split"
    lang = (
        "si"
        if re.search(r"[\u0d80-\u0dff]", q)
        else "ta"
        if re.search(r"[\u0b80-\u0bff]", q)
        else "en"
        if q.isascii()
        else "und"
    )
    return Route(
        query,
        q,
        intent,
        tuple(docs),
        kind,
        n if listing else None,
        section,
        strategy in ("sections", "structure") and not section,
        strategy,
        lang,
        ask,
        tuple(dict.fromkeys(re.findall(r'\b[A-Z][A-Z0-9_-]{2,}\b|"(?:[^"]+)"', query))),
    )
