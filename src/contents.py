"""Resolve numbered references against the indexed table of contents."""

import re
from collections import defaultdict
from difflib import get_close_matches

from src.prompt_builder import BuiltPrompt

UNITS = "one two three four five six seven eight nine".split()
ORD = "first second third fourth fifth sixth seventh eighth ninth".split()
NUMBERS = {word: i for words in (UNITS, ORD) for i, word in enumerate(words, 1)}
for words in (
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen",
    "tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth",
):
    NUMBERS.update({word: i for i, word in enumerate(words.split(), 10)})
for i, tens in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2):
    NUMBERS[tens] = NUMBERS[tens[:-1] + "ieth"] = i * 10
    for unit in UNITS + ORD:
        NUMBERS[tens + " " + unit] = i * 10 + NUMBERS[unit]


def number(words):
    phrase = " ".join(words)
    if phrase in NUMBERS:
        return NUMBERS[phrase]
    if len(words) != 1:
        return None
    match = re.fullmatch(r"(\d{1,3})(?:st|nd|rd|th)?", phrase)
    if match:
        return int(match[1])
    if len(phrase) >= 4 and phrase not in (
        "from",
        "that",
        "then",
        "this",
        "what",
        "there",
        "them",
        "about",
        "with",
    ):
        closest = get_close_matches(phrase, NUMBERS, n=1, cutoff=0.79)
        if closest:
            return NUMBERS[closest[0]]


def lookup(plan, docs, history, result):
    """Count scoped identifiers and cite the evidence used to construct each row."""
    kind = plan.target
    matching = [
        (key, doc)
        for key, doc in docs.items()
        if any(s["kind"] == kind for s in doc["claims"] + doc["sections"])
    ]
    if len(matching) != 1:
        if len(matching) > 1:
            result.status = "clarification"
            return None, "Which PDF should I use? Include its filename."
        return None
    key, doc = matching[0]
    claims = {s["number"]: s for s in doc["claims"] if s["kind"] == kind}
    expected = next(iter(claims)) if len(claims) == 1 else None
    cache = doc.setdefault("_resolved", {})
    if kind not in cache:
        cache[kind] = resolve(doc, kind, expected)
    items, conflicts, numeric = cache[kind]
    result.total_candidates_searched = len(doc["sections"])
    if not items and not claims:
        return None
    sources = {}

    def cite(s):
        sid = f"S{len(sources) + 1}"
        sources[sid] = dict(
            source_id=sid,
            document_id=key,
            source=doc["source"],
            page=s["page"],
            chunk_id=s["children"][0] if "children" in s else s["chunk_id"],
            text=s.get("original_text") or s["text"],
            heading=s.get("heading", ""),
            score=0.0,
        )
        return f"[{sid}]" + (" " + cite(s["corroboration"]) if s.get("corroboration") else "")

    lines = []
    ids = list(items)
    limit = expected or plan.count or (max(map(int, ids)) if numeric else 0)
    missing = [str(i) for i in range(1, min(limit, 10000) + 1) if str(i) not in items] if numeric else []
    coverage = doc["coverage"]
    partial = bool(
        conflicts
        or missing
        or len(claims) > 1
        or coverage.get("read") != coverage.get("pages")
        or coverage.get("failed_pages")
        or (expected and len(ids) != expected)
        or (plan.count and len(ids) < plan.count)
    )
    if plan.section:
        if plan.section not in items:
            result.status = "insufficient"
            return None, f"I could not verify {kind} {plan.section} from the indexed headings."
        ids = [plan.section]
        partial = False
    else:
        for n, s in claims.items():
            lines.append(f"The document mentions {n} {kind}s {cite(s)}.")
        if missing:
            lines.append(
                "Unverified numbers: " + ", ".join(missing[:60]) + (" ..." if len(missing) > 60 else "")
            )
        if conflicts:
            lines.append("Conflicting or out-of-range identifiers: " + ", ".join(sorted(conflicts)[:30]))
        if plan.count and len(ids) != plan.count:
            lines.append(f"Requested {plan.count}. Found {len(ids)} distinct entries.")
        if any("corroboration" in s for s in items.values()):
            lines.append("Paired citations indicate numbers cross-checked against another listing.")
        if "remaining" in plan.normalized:
            prior = {
                i
                for m in history or []
                if m.get("route", {}).get("target") == kind and key in m["route"]["documents"]
                for i in m.get("identifiers", [])
            }
            ids = [i for i in ids if i not in prior]
        if plan.count and "first" in plan.normalized:
            ids = ids[: plan.count]
        elif plan.count and "last" in plan.normalized:
            ids = ids[-plan.count :]
        if partial or expected is None:
            result.coverage_note = "Observed entries only. Full coverage could not be verified."
    result.status = "partial" if partial or result.coverage_note else "answered"
    if plan.intent == "COUNT" and not items:
        lines.insert(0, "I could verify a stated total only. No individual entries could be confirmed.")
        result.status = "partial"
    elif plan.intent == "COUNT":
        # Link one citation per page with all matching excerpts for that page.
        grouped_pages = defaultdict(list)
        for i in ids:
            s = items[i]
            grouped_pages[s["page"]].append(s)
            if "corroboration" in s:
                ref = s["corroboration"]
                grouped_pages[ref["page"]].append(ref)
        refs = " ".join(
            cite(
                dict(
                    rows[0],
                    corroboration=None,
                    original_text="\n".join(r["original_text"] for r in rows),
                )
            )
            for rows in grouped_pages.values()
        )
        lines.insert(0, f"I found {len(ids)} distinct {kind} entries in the indexed evidence. {refs}")
    else:
        for ident in ids:
            s = items[ident]
            label = kind.title() + (" " + ident if s["number"] else "")
            lines.append(f"**{label}** \u2014 {s['heading']} {cite(s)}")
            if plan.section and re.search(
                r"\b(explain|meaning|mean|how|why|explanation|describe)\b", plan.normalized
            ):
                primary = next(
                    (
                        r
                        for r in doc["sections"]
                        if r["kind"] == kind
                        and r["number"] == ident
                        and r["method"] == "heading"
                        and r["heading"].casefold() == s["heading"].casefold()
                    ),
                    None,
                )
                body = (primary or s)["original_text"].splitlines()[1:]
                detail = next((v for v in body if not v.isupper() and len(v.split()) >= 5), None)
                if detail:
                    reference = cite(primary) if primary and primary is not s else "[S1]"
                    lines.append(f"From the passage: {detail} {reference}")
                else:
                    result.coverage_note = "Only the heading was verified."
        result.identifiers = ids
    result.results = list(sources.values())
    if not lines:
        return None, "No additional verified entries were found."
    return BuiltPrompt("", "", [], sources, result.results), "\n\n".join(lines)


def resolve(doc, kind, expected):
    records = [s for s in doc["sections"] if s["kind"] == kind]
    toc = [s for s in records if s["method"] == "contents"]
    if toc:
        # A dense page of references can corroborate a damaged title, never
        # contribute a new entry by itself. Require a unique prefix match.
        from collections import Counter
        from difflib import SequenceMatcher

        freq = Counter(s["page"] for s in records if s["method"] != "contents")
        refs = [s for s in records if freq[s["page"]] >= 3 and s["method"] != "contents"]
        occupied = {(s["page"], s["position"] + 1) for s in toc}
        candidates = toc + [
            s
            for s in doc["sections"]
            if s["kind"] == "unresolved" and (s["page"], s["position"]) not in occupied
        ]
        counts = Counter(s["number"] for s in toc)
        records = []
        for s in candidates:
            ident = s["number"]
            if (
                ident is None
                or counts[ident] > 1
                or (expected and ident.isdigit() and int(ident) > expected)
            ):

                def compact(text):
                    return "".join(re.findall(r"[a-z]+", text.lower()))

                title = compact(s["heading"])
                matches = {}
                for ref in refs:
                    prefix = compact(ref["heading"])
                    if (
                        len(prefix) >= 8
                        and SequenceMatcher(None, prefix, title[: len(prefix)]).ratio() >= 0.88
                    ):
                        matches[ref["number"]] = ref
                if len(matches) == 1:
                    num, ref = next(iter(matches.items()))
                    if num and num.isdigit() and (not expected or int(num) <= expected):
                        s = dict(s, number=num, corroboration=ref)
            if s["number"]:
                records.append(s)
        # A standalone primary chapter heading can supply an absent TOC row.
        records.extend(
            s
            for s in doc["sections"]
            if s["kind"] == kind
            and s["method"] == "heading"
            and freq[s["page"]] == 1
            and s["position"] == 0
            and s["number"] not in {r["number"] for r in records}
            and re.match(r"^[^\n]*\d+[:.)-]", s["original_text"])
        )
    grouped = defaultdict(dict)
    conflicts = set()
    for s in records:
        ident = s["number"] or s["heading"].split("|")[0].strip().casefold()
        if (
            expected
            and ident.isdigit()
            and int(ident) > expected
            and s["method"] == "contents"
            and int(ident) > max(expected * 10, 100)
        ):
            conflicts.add(ident)
            continue
        grouped[ident].setdefault(" ".join(s["heading"].lower().split()), s)
    items = {}
    for ident, variants in grouped.items():
        if len(variants) > 1:
            conflicts.add(ident)
        else:
            items[ident] = next(iter(variants.values()))
    numeric = bool(items) and all(i.isdigit() for i in items)
    if all(re.fullmatch(r"\d+(\.\d+)*", i) for i in items):
        items = dict(sorted(items.items(), key=lambda pair: tuple(map(int, pair[0].split(".")))))
    return items, conflicts, numeric
