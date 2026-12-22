"""Page-local evidence records. Never fill gaps from adjacent numbers."""

from collections import defaultdict
import re

KINDS = r"functional requirement|requirement|feature|employee|chapter|part|section|article|rule|law|step|item|principle|lesson|policy|clause|unit|module|appendix"
GROUP = re.compile(rf"^(?:\d+[.)]?\s+)?(?:application |key |main )?({KINDS})s(?: list)?\s*:?$", re.I)
HEAD = re.compile(
    rf"^(?P<kind>{KINDS})['’]?\s*#?\s*(?P<num>\d+(?:\.\d+)*)(?=$|[\s:.)-])[\s:.)-]*(?P<title>.*)$", re.I
)
CLAIM = re.compile(rf"\b(\d{{1,5}})\s+({KINDS})s\b", re.I)
NUMBER = re.compile(r"^(\d+(?:\.\d+)*)(?:[.)]|\s*[-:])?\s+(.+)$")
BULLET = re.compile(r"^(?:[-*•]|\d+[.)])\s+(.+)$")


def documents(chunks):
    grouped = defaultdict(lambda: defaultdict(list))
    for c in chunks:
        if c.get("text") and "page" in c and "source" in c:
            grouped[c["document_id"]][c["page"]].append(c)
    return grouped


def build(chunks):
    index = {}
    for doc, pages in documents(chunks).items():
        sections, claims, parents = [], [], {}
        group = None
        for page, children in sorted(pages.items()):
            first = children[0]
            text = first.get("page_text") or "\n".join(c["text"] for c in children)
            lines = [s.strip() for s in text.splitlines() if s.strip()]
            if not lines or re.fullmatch(r"(?:subject |back )?index", lines[0], re.I):
                continue
            toc = sum(bool(re.search(r"\bpage\s*\d", s, re.I)) for s in lines) >= 3 or any(
                re.fullmatch(r"(table of )?contents", s, re.I) for s in lines[:3]
            )
            for m in CLAIM.finditer(text):
                claims.append(
                    dict(
                        kind=m[2].lower(),
                        number=int(m[1]),
                        text=m[0],
                        page=page,
                        chunk_id=first["chunk_id"],
                    )
                )
            for pos, raw in enumerate(lines):
                line = raw.lstrip("# ").strip()
                kind = num = None
                title = ""
                method = "heading"
                # Join spaced digits only in explicit contents markers.
                marker = re.fullmatch(
                    r"([A-Za-z ]+?)['\u2019]?\s+([0-9 ]+)\s+(page|/mge)\s*(\S+)", line, re.I
                )
                if marker:
                    name = marker[1].lower().replace(" ", "").replace("vv", "w")
                    if name not in KINDS.split("|"):
                        name = marker[1].lower()
                    line = name + " " + marker[2].replace(" ", "") + " page " + marker[4]
                match = HEAD.match(line)
                if match:
                    kind, num, title = match.groups()
                    kind = kind.lower()
                    group = None
                    if re.match(r"^page\s*\S*$", title, re.I):
                        title, method = "", "contents"
                    elif re.search(r"\.{2,}\s*\d+$", title):
                        title = re.sub(r"\.{2,}\s*\d+$", "", title).strip()
                        method = "contents"
                    elif title.endswith((".", "?", "!")) and not title.isupper():
                        continue
                    if (
                        method != "contents"
                        and title
                        and (
                            not re.search(r"[A-Za-z]{3}", title)
                            or (
                                not re.search(r"\d\s*[:.)-]", line)
                                and not title.istitle()
                                and not title.isupper()
                            )
                        )
                    ):
                        continue
                    if not title and pos + 1 < len(lines) and not HEAD.match(lines[pos + 1]):
                        title = lines[pos + 1]
                        if method != "contents" and not title.isupper() and not title.istitle():
                            continue
                        if title.endswith(",") and pos + 2 < len(lines) and lines[pos + 2].isupper():
                            title += " " + lines[pos + 2]
                elif toc and line.isupper() and pos and re.search(r"\bpage\s*\S+", lines[pos - 1], re.I):
                    kind, title, method = "unresolved", line, "contents"
                elif m := GROUP.match(line):
                    group = m[1].lower()
                    kind, title = "heading", line
                elif "|" in line:
                    cells = [s.strip() for s in line.strip("|").split("|")]
                    header = re.fullmatch(rf"({KINDS})s?(?: id| name)?", cells[0], re.I)
                    if header:
                        group = header[1].lower()
                        continue
                    if not group or not cells[0] or not re.search(r"\w", cells[0]):
                        continue
                    kind, title, method = group, line, "table"
                    num = cells[0] if cells[0].isdigit() else None
                elif group and (m := BULLET.match(line)):
                    kind, title, method = group, m[1], "list"
                    num = line.split(".")[0].split(")")[0] if line[0].isdigit() else None
                elif (m := NUMBER.match(line)) and not line.endswith("."):
                    num, title = m.groups()
                    kind = group or "section"
                elif (
                    raw.startswith("#") or line.isupper() or line in first.get("bookmarks", [])
                ) and len(line) < 110:
                    if pos and HEAD.match(lines[pos - 1]):
                        continue
                    kind, title, group = "heading", line, None
                else:
                    continue
                if not title or len(title) > 240 or (num and len(num) > 20):
                    continue
                level = {"part": 1, "chapter": 2}.get(kind, 3 + (num or "").count("."))
                if raw.startswith("#"):
                    level = len(raw) - len(raw.lstrip("#"))
                for depth in list(parents):
                    if depth >= level:
                        del parents[depth]
                parent = parents[max(parents)] if parents else None
                section_id = f"{doc}:{page}:{pos}"
                end = next(
                    (j for j in range(pos + 1, min(pos + 8, len(lines))) if HEAD.match(lines[j])),
                    pos + 8,
                )
                original = "\n".join(lines[pos:end])[:1000]
                ids = [c["chunk_id"] for c in children if raw in c["text"] or title in c["text"]]
                sections.append(
                    dict(
                        section_id=section_id,
                        kind=kind,
                        number=num,
                        heading=title,
                        page=page,
                        page_end=page,
                        parent=parent,
                        position=pos,
                        original_text=original,
                        children=ids or [first["chunk_id"]],
                        method="contents" if toc else method,
                    )
                )
                for depth, ancestor in parents.items():
                    if depth < level:
                        ancestor["page_end"] = page
                parents[level] = sections[-1]
                sections[-1]["parent"] = parent["section_id"] if parent else None
        by_section = {s["section_id"]: s for s in sections}
        for children in pages.values():
            for child in children:
                parent = by_section.get(child.get("section_id"))
                if parent is not None:
                    parent["page_end"] = max(parent["page_end"], child["page"])
                    if child["chunk_id"] not in parent["children"]:
                        parent["children"].append(child["chunk_id"])
        index[doc] = dict(
            sections=sections,
            claims=claims,
            source=first["source"],
            title=first.get("document_title") or first["source"],
            coverage=first.get("coverage", {}),
        )
    return index
