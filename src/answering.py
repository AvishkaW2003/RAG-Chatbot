"""Question routing, balanced document coverage and local evidence checks."""
import re
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from src.hybrid import terms
from src.prompt_builder import extract_cited_source_ids

GUIDANCE = {
    "contents": "Give the requested numbered entry's title first, then briefly explain it.",
    "summary": "Summarize each document's purpose, major sections and conclusions. Cite each point.",
    "comparison": "Compare the named PDFs by topic. Cite each side separately. Mark missing information as unspecified.",
    "page": "Use only the requested page and identify its PDF.",
    "list": "List distinct items in document order, with an inline citation for each.",
    "followup": "Resolve references using chat history. Treat past answers as unverified. Cite fresh evidence.",
    "question": "Answer directly. For yes/no questions, distinguish missing evidence from a negative answer.",
}
ORDINAL_WORDS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
ORDINAL = re.compile(r"\b(" + "|".join(ORDINAL_WORDS) + r"|\d{1,3}(?:st|nd|rd|th))\b", re.I)
PAGE = re.compile(r"\bpage\s*#?\s*(\d+)\b", re.I)


def contents_entry(question, chunks):
    """Recover an entry split across chunks of a single contents page."""
    match = re.fullmatch(
        r"\s*(?:(?:what (?:is|ia)|explain|show me|tell me about)\s+)?(?:the\s+)?"
        rf"(?:({ORDINAL.pattern})\s+(law|low|rule|chapter|section)|"
        r"(law|low|rule|chapter|section)\s*#?(\d{1,3}))\s*[?.!]*", question, re.I
    )
    if not match:
        return None
    ordinal, _, kind, label, digits = match.groups()
    kind = (kind or label).lower()
    if kind == "low":
        kind = "law"
    word = (ordinal or digits).lower()
    number = ORDINAL_WORDS.index(word) + 1 if word in ORDINAL_WORDS else int(re.match(r"\d+", word)[0])
    marker = re.compile(rf"(?im)^{kind}['’]?\s+(\d+)\s+page\s+\S+[ \t]*$")
    entries = {}
    for i, chunk in enumerate(chunks):
        for heading in marker.finditer(chunk["text"]):
            if int(heading[1]) != number:
                continue
            body = chunk["text"][heading.end():]
            for neighbor in chunks[i+1:i+4]:
                if neighbor["document_id"] != chunk["document_id"] or neighbor["page"] != chunk["page"]:
                    break
                if marker.search(body):
                    break
                body += "\n" + neighbor["text"]
            body = marker.split(body, maxsplit=1)[0].strip()
            if body:
                entries[chunk["document_id"]] = dict(chunk, text=heading[0] + "\n" + body)
    if len(entries) == 1:
        return f"Explain {kind} {number}.", next(iter(entries.values()))


def _last_assistant_has_list(history) -> bool:
    for msg in reversed(history or []):
        if msg.get("role") == "assistant":
            items = re.findall(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+(.+)", msg.get("content", ""))
            return len(items) >= 2
    return False


def classify(question, history, overview):
    q = question.lower()
    if PAGE.search(q):
        return "page"
    if re.search(r"\b(compare|comparison|differences?|versus|vs)\b", q) and (
        re.search(r"\b(pdfs?|documents?|files?|both|them|these|two)\b", q) or q.strip(" ?") == "what are the differences"
    ):
        return "comparison"
    if re.search(
        r"\b(list\s+(?:down|out|all|every)|(?:list|show|name|identify|enumerate)\s+(?:me\s+)?(?:all|every|\d+))\b",
        q,
    ):
        return "list"
    if re.search(r"\b(summari[sz]e|summary|overview)\b", q) and not re.search(r"\b(it|that|this answer)\b", q):
        return "summary"
    if history and (
        (ORDINAL.search(q) and _last_assistant_has_list(history))
        or re.search(
            r"\b(it|its|that|they|them|those|these|elaborate|simplify|explain more|more details|this one)\b", q
        )
    ):
        return "followup"
    if overview.search(q) or re.search(r"\b(overview|summary|summari[sz]e|main points)\b", q):
        return "summary"
    return "question"


def contextualize(question, history):
    previous = ""
    for msg in reversed(history or []):
        content = msg.get("content", "").strip()
        if msg.get("role") == "assistant" and not previous:
            if not re.search(r"could not be found|couldn't find|not mentioned", content, re.I):
                previous = re.sub(r"\[S[\d,S\s]+\]", "", content)
        if msg.get("role") == "user" and content and content != question:
            ordinal = ORDINAL.search(question)
            if ordinal and previous:
                items = re.findall(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+(.+)", previous)
                word = ordinal[0].lower()
                index = int(word[:-2]) if word[0].isdigit() else ORDINAL_WORDS.index(word) + 1
                if 1 <= index <= len(items):
                    return f"{items[index-1][:240]} {question}"
            if re.search(r"\b(it|its|that|they|them|those|these|elaborate|simplify|explain more|more details|this one)\b", question, re.I):
                return f"{content[:300]} {previous[:180]} {question}".strip()
            return question
    return question


def document_scope(question, chunks):
    names = {c["source"] for c in chunks}
    named = set()
    remaining = question
    for name in sorted(names, key=len, reverse=True):
        pattern = r"(?<![\w.-])" + re.escape(name) + r"(?!\w)"
        remaining, count = re.subn(pattern, " ", remaining, flags=re.I)
        if count:
            named.add(name)
    remaining = remaining.casefold()
    if re.search(r"[\w-]+\.pdf\b", remaining):
        return []
    if not named:
        named = {name for name in names if len(Path(name).stem) >= 4 and
                 re.search(r"\b" + re.escape(Path(name).stem) + r"\b", question, re.I)}
    return [c for c in chunks if c["source"] in named] if named else chunks


def balanced(chunks):
    """Interleave documents and spread long documents across the available budget."""
    groups = defaultdict(list)
    for c in chunks:
        groups[c["document_id"]].append(c)
    for group in groups.values():
        # Visit both ends and recursively cover the middle before nearby passages.
        if len(group) > 2:
            order = [0, len(group) - 1]
            intervals = [(1, len(group) - 2)]
            for left, right in intervals:
                if left > right:
                    continue
                mid = (left + right) // 2
                order.append(mid)
                intervals.extend([(left, mid - 1), (mid + 1, right)])
            group[:] = [group[i] for i in order]
    return [c for row in zip_longest(*groups.values()) for c in row if c]


def excerpts(chunks, budget, question, comparison=False):
    """Use complete passages when possible, otherwise select representative sentences."""
    if sum(len(c["text"]) + 360 for c in chunks) <= budget:
        return balanced(chunks) if comparison else chunks
    allowance = max(160, budget // max(1, len(chunks)) - 360)
    focus = set(terms(question))
    frequencies = Counter(t for c in chunks for t in set(terms(c["text"])))

    def importance(sentence):
        words = set(terms(sentence))
        centrality = sum(frequencies[w] for w in words) / (len(chunks) * max(1, len(words)))
        return len(words & focus) + centrality

    result = []
    for c in balanced(chunks):
        text = c["text"]
        if len(text) <= allowance:
            result.append(c)
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        best = max(sentences, key=importance)
        start = min(text.index(best), len(text) - allowance)
        excerpt = text[start:start + allowance].strip()
        result.append(dict(c, text=excerpt, shortened=True))
    return result


def evidence_warnings(answer, prompt, mode):
    """Flag weak lexical support and unsupported numbers, without asserting entailment."""
    warnings = []
    if not answer.strip():
        return ["The model returned an empty answer."]
    if re.search(r"could not be found|couldn't find|insufficient information|not enough information", answer, re.I):
        if len(answer.splitlines()) == 1 and "[S" not in answer:
            return []
    docs = set()
    for claim in re.split(r"\n+|(?<=[.!?])\s+(?!\[S)", answer):
        ids, _ = extract_cited_source_ids(claim, set(prompt.source_map))
        plain = re.sub(r"\[S[\d,S\s]+\]", "", claim)
        plain = re.sub(r"^\s*(?:\d+[.)]|[-*])\s+", "", plain)
        if not plain.strip() or plain.startswith("#") or plain.rstrip().endswith(":"):
            continue
        if not ids:
            if re.search(
                r"could not be found|couldn't find|cannot be found|can't be found|not mentioned|insufficient|not enough information",
                plain,
                re.I,
            ):
                continue
            if len(terms(plain)) >= 2:
                warnings.append("Some statements lack a valid citation.")
            continue
        docs.update(prompt.source_map[i]["document_id"] for i in ids)
        evidence = " ".join(prompt.source_map[i]["text"] for i in ids)
        numbers = r"\b\d+(?:\.\d+)?\b"
        if set(re.findall(numbers, plain)) - set(re.findall(numbers, evidence)):
            warnings.append("A number in the answer is missing from its cited passage.")
        for acronym in re.findall(r"\b[A-Z]{2,10}\b", plain):
            if acronym not in {"YES", "NO", "PDF", "ID"} and not re.search(
                r"\b" + re.escape(acronym) + r"\b", evidence, re.I
            ):
                warnings.append(f"Check the reference to {acronym}. That term is absent from the cited passage.")
        words = set(terms(plain))
        if words and len(words.intersection(terms(evidence))) / len(words) < .25:
            warnings.append("A statement shares little wording with its cited passage. Check the source.")
    if mode == "comparison" and len(docs) < len({c["document_id"] for c in prompt.included_sources}):
        warnings.append("The comparison does not cite every included PDF.")
    return list(dict.fromkeys(warnings))
