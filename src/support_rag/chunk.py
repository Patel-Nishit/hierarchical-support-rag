"""Step 3: turn parsed pages into hierarchical chunks with parent links and metadata.

Levels (parent -> child):
  page        title + description + intro          (Step 4 adds an LLM summary here)
  section     ## text + an outline of its subsections
  subsection  ### text
  term        one term and its definition, found inside any of the above

A node too big for the embedding model is split into parts. Parts share a node_id;
parent_id always points at a node_id, so "fetch the parent" = all chunks of that node.
"""

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from support_rag.fetch import CLONE_DIR
from support_rag.enrich import load_cache
from support_rag.parse import Page, parse_all

OUT_FILE = Path("data/chunks/chunks.jsonl")

# bge-small reads at most 512 tokens; ~4 chars per token leaves room for the breadcrumb.
# shortcut: chars/4 is an estimate, switch to the model's tokenizer if chunks get truncated.
MAX_CHARS = 1500

FENCE = re.compile(r"(^\s*```.*?^\s*```[^\n]*$)", re.S | re.M)
# "- **Term**: definition", also "- **Term** (optional) - definition"
BOLD_TERM = re.compile(r"^\s*[-*]\s+\*\*([^*]{2,40})\*\*(?:\s*\([^)]{1,40}\))?\s*[:—–-]\s+(.{30,})$", re.M)
# A table is a definition list when its LAST column explains the first, whatever the first is called
# (Action, Variable, Claim, Command...). Found by surveying all table headers in the docs.
DEFINITION_COLUMN = re.compile(r"^(description|meaning|what it does|explanation|purpose|details)$", re.I)
TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}")


@dataclass
class Chunk:
    id: str  # unique per chunk: node_id + part
    node_id: str  # the page/section/subsection/term this text belongs to
    parent_id: str | None  # node_id of the parent; None for pages
    level: str  # page | section | subsection | term
    text: str  # what the LLM reads and the user sees in a citation
    embed_text: str  # breadcrumb + text: what we embed, so "Auth > Passwords" context is in the vector
    metadata: dict = field(default_factory=dict)


def make_id(*parts: str) -> str:
    # Deterministic: same page + same position => same id on every run, so re-ingest can upsert.
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Pack paragraphs into pieces <= max_chars. A code block is one unbreakable block unless it alone is too big."""
    blocks = []
    for i, part in enumerate(FENCE.split(text)):
        if i % 2:  # odd items are the captured code fences
            blocks.append(part.strip())
        else:
            blocks += [p.strip() for p in part.split("\n\n") if p.strip()]

    pieces, cur = [], ""
    for b in blocks:
        for small in _hard_split(b, max_chars):
            if cur and len(cur) + 2 + len(small) > max_chars:
                pieces.append(cur)
                cur = small
            else:
                cur = f"{cur}\n\n{small}" if cur else small
    if cur:
        pieces.append(cur)
    return pieces


def _hard_split(block: str, max_chars: int) -> list[str]:
    """Last resort for one oversized block: cut at line breaks, then mid-line."""
    if len(block) <= max_chars:
        return [block]
    out, cur = [], ""
    for line in block.splitlines():
        while len(line) > max_chars:
            out.append(line[:max_chars])
            line = line[max_chars:]
        if cur and len(cur) + 1 + len(line) > max_chars:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    return out + ([cur] if cur else [])


def extract_terms(text: str) -> list[tuple[str, str, str]]:
    """(term, definition, source) from bold-term bullets and Term|Description tables."""
    terms = []
    for m in BOLD_TERM.finditer(text):
        term = m.group(1).strip()
        if len(term.split()) <= 4:  # longer "terms" are feature bullets, not definitions
            terms.append((term, m.group(2).strip(), "bold_list"))

    lines = text.splitlines()
    for i, line in enumerate(lines[:-1]):
        header = [c.strip() for c in line.strip().strip("|").split("|")]
        is_table = line.strip().startswith("|") and TABLE_SEPARATOR.match(lines[i + 1].strip())
        if is_table and len(header) >= 2 and DEFINITION_COLUMN.match(header[-1]):
            for row in lines[i + 2 :]:  # skip the |---|---| separator
                cells = [c.strip() for c in row.strip().strip("|").split("|")]
                if not row.strip().startswith("|") or len(cells) < 2:
                    break
                term, definition = cells[0].strip("` "), cells[-1]
                if term and len(definition) >= 15:
                    terms.append((term, definition, "table"))
    return terms


def chunk_page(page: Page, commit: str, enrichment: dict | None = None) -> list[Chunk]:
    """enrichment: this page's Step 4 row (summary + real_terms), or None if not summarised yet."""
    category = page.path.split("/")[0].removesuffix(".mdx")
    chunks: list[Chunk] = []

    def emit(level: str, node_id: str, parent_id: str | None, crumbs: list[str], anchor: str, text: str, **extra):
        pieces = split_text(text) or [text]
        for i, piece in enumerate(pieces):
            embed_text = " > ".join(crumbs) + "\n\n" + piece
            chunks.append(
                Chunk(
                    id=make_id(node_id, str(i)),
                    node_id=node_id,
                    parent_id=parent_id,
                    level=level,
                    text=piece,
                    embed_text=embed_text,
                    metadata={
                        "page_path": page.path,
                        "page_title": page.title,
                        "url": page.url + (f"#{anchor}" if anchor else ""),
                        "category": category,
                        "heading_path": crumbs,
                        "part": i + 1,
                        "n_parts": len(pieces),
                        "char_count": len(piece),
                        "has_code": "```" in piece,
                        "content_hash": hashlib.sha1(embed_text.encode()).hexdigest()[:16],  # changes => re-embed
                        "source_commit": commit,
                        **extra,
                    },
                )
            )

    def emit_terms(text: str, parent_id: str, crumbs: list[str], anchor: str):
        for ti, (term, definition, source) in enumerate(extract_terms(text)):
            if source == "bold_list" and enrichment and term not in enrichment["real_terms"]:
                continue  # the LLM judged this bullet a feature/UI label, not a definition
            tid = make_id(parent_id, "term", str(ti), term)  # index: a term can repeat under one parent
            emit("term", tid, parent_id, crumbs, anchor, f"{term}: {definition}", term=term, term_source=source)

    page_id = make_id(page.path)
    summary = enrichment["summary"] if enrichment else ""
    page_text = "\n\n".join(x for x in (page.title, summary, page.subtitle or page.description, page.intro) if x)
    emit("page", page_id, None, [page.title], "", page_text, has_summary=bool(summary))
    emit_terms(page.intro, page_id, [page.title], "")

    is_glossary = page.path == "resources/glossary.mdx"
    for si, sec in enumerate(page.sections):
        sec_id = make_id(page.path, str(si), sec.heading)
        crumbs = [page.title, sec.heading]
        if is_glossary:  # every ## on the glossary page *is* a definition
            first_para = sec.text.split("\n\n")[0]
            emit("term", sec_id, page_id, crumbs, sec.anchor, f"{sec.heading}: {first_para}",
                 term=sec.heading, term_source="glossary")
            continue
        outline = "\n".join(f"- {s.heading}" for s in sec.subsections)
        sec_text = "\n\n".join(x for x in (sec.text, f"Covers:\n{outline}" if outline else "") if x)
        if sec_text:
            emit("section", sec_id, page_id, crumbs, sec.anchor, sec_text)
            emit_terms(sec.text, sec_id, crumbs, sec.anchor)
        for ci, sub in enumerate(sec.subsections):
            if not sub.text:
                continue
            sub_id = make_id(page.path, str(si), str(ci), sub.heading)
            sub_crumbs = crumbs + [sub.heading]
            emit("subsection", sub_id, sec_id, sub_crumbs, sub.anchor, sub.text)
            emit_terms(sub.text, sub_id, sub_crumbs, sub.anchor)
    return chunks


def build_chunks() -> list[Chunk]:
    """Parse every page and chunk it, with integrity checks. Used by `chunk-docs` and `ingest`."""
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=CLONE_DIR,
                            capture_output=True, text=True, check=True).stdout.strip()
    pages = [p for p in parse_all() if p.intro or p.sections]  # 2 pages are generated at build time: empty here
    enrichments = load_cache()
    print(f"{sum(p.path in enrichments for p in pages)}/{len(pages)} pages have an LLM summary")
    chunks = [c for p in pages for c in chunk_page(p, commit, enrichments.get(p.path))]
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    node_ids = {c.node_id for c in chunks}
    assert all(c.parent_id is None or c.parent_id in node_ids for c in chunks), "dangling parent link"
    return chunks


def main() -> None:
    chunks = build_chunks()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")

    by_level: dict[str, int] = {}
    for c in chunks:
        by_level[c.level] = by_level.get(c.level, 0) + 1
    sizes = sorted(len(c.text) for c in chunks)
    print(f"{len({c.metadata['page_path'] for c in chunks})} pages -> {len(chunks)} chunks {by_level}")
    print(f"chunk size chars: median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
    print(f"written to {OUT_FILE}")


if __name__ == "__main__":
    main()
