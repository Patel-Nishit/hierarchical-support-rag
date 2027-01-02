"""Step 2: turn each MDX page into a clean heading tree.

Page (title, url, intro)
  └─ Section (## heading)
       └─ Subsection (### heading; deeper headings stay inside its text)
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from support_rag.fetch import CLONE_DIR, DOCS_PATH, PARTIALS_PATH

DOCS_DIR = CLONE_DIR / DOCS_PATH
PARTIALS_DIR = CLONE_DIR / PARTIALS_PATH
BASE_URL = "https://supabase.com/docs/guides"
OUT_FILE = Path("data/parsed/pages.jsonl")

FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
FENCE = re.compile(r"^\s*```.*?^\s*```[^\n]*$", re.S | re.M)  # fenced code block
PARTIAL = re.compile(r'<\$Partial\s+path="([^"]+)"\s*/>')
# A JSX component tag: <Tabs ...>, </TabPanel>, <$Show if="...">, <Image .../>.
# Capitalised or $-prefixed, so plain HTML like <br> is left alone. May span lines.
JSX_TAG = re.compile(r"</?\$?[A-Z][\w.$]*(?:\s[^<>]*?)?/?>", re.S)
SELF_CLOSING_SAMPLE = re.compile(r"<\$CodeSample\b[^<>]*?/>", re.S)  # points at external files: drop
IMPORT_EXPORT = re.compile(r"^(import|export) .*$", re.M)
HEADING = re.compile(r"^\s*(#{2,6})\s+(.+?)\s*#*\s*$")
CUSTOM_ANCHOR = re.compile(r"\s*\[#([\w-]+)\]\s*$")  # "## Features [#rest-api-overview]"


@dataclass
class Section:
    heading: str
    anchor: str = ""  # URL fragment for citations, e.g. "with-email"
    text: str = ""
    subsections: list["Section"] = field(default_factory=list)


@dataclass
class Page:
    path: str  # relative to the guides folder, e.g. auth/passwords.mdx
    url: str
    title: str
    subtitle: str
    description: str
    intro: str  # text before the first ## heading
    sections: list[Section]


def expand_partials(text: str, depth: int = 0) -> str:
    def load(m: re.Match) -> str:
        f = PARTIALS_DIR / m.group(1)
        # One include upstream points at a file that does not exist; skip rather than crash.
        return expand_partials(f.read_text(), depth + 1) if f.exists() and depth < 3 else ""

    return PARTIAL.sub(load, text)


def strip_jsx(text: str) -> str:
    """Remove component tags but keep the prose inside them. Code blocks are untouched."""
    out, last = [], 0
    for m in FENCE.finditer(text):
        out.append(_clean_prose(text[last : m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(_clean_prose(text[last:]))
    return re.sub(r"\n{3,}", "\n\n", "".join(out)).strip()


def _clean_prose(s: str) -> str:
    s = SELF_CLOSING_SAMPLE.sub("", s)
    s = IMPORT_EXPORT.sub("", s)
    s = JSX_TAG.sub("", s)
    return re.sub(r"^[ \t]+", "", s, flags=re.M)  # JSX children are indented; markdown would read that as code


def slugify(heading: str) -> str:
    """Same idea as the docs site's heading ids: lowercase, drop punctuation, spaces to hyphens."""
    s = re.sub(r"[^\w\s-]", "", heading.lower()).strip()
    return re.sub(r"\s+", "-", s)


MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")  # "[pg_cron](/docs/...)" -> "pg_cron"


def make_section(raw_heading: str) -> Section:
    m = CUSTOM_ANCHOR.search(raw_heading)
    heading = MD_LINK.sub(r"\1", CUSTOM_ANCHOR.sub("", raw_heading))
    return Section(heading=heading, anchor=m.group(1) if m else slugify(heading))


def split_headings(body: str) -> tuple[str, list[Section]]:
    """Walk lines, skipping code fences, and nest ## / ### into a tree."""
    intro: list[str] = []
    sections: list[Section] = []
    lines_of: list[tuple[Section, list[str]]] = []  # each node and the lines collected for it
    buf = intro  # lines go to whichever node we are currently inside
    in_code = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else HEADING.match(line)
        level = len(m.group(1)) if m else 0
        if level == 2 or (level == 3 and not sections):  # a ### before any ## acts as a section
            node = make_section(m.group(2))
            sections.append(node)
        elif level == 3:
            node = make_section(m.group(2))
            sections[-1].subsections.append(node)
        else:
            buf.append(line)  # #### and deeper stay as text inside the current node
            continue
        buf = []
        lines_of.append((node, buf))

    for node, lines in lines_of:
        node.text = "\n".join(lines).strip()
    return "\n".join(intro).strip(), sections


def parse_page(file: Path) -> Page:
    raw = file.read_text()
    m = FRONTMATTER.match(raw)
    meta = (yaml.safe_load(m.group(1)) or {}) if m else {}
    body = strip_jsx(expand_partials(raw[m.end() :] if m else raw))
    intro, sections = split_headings(body)
    rel = file.relative_to(DOCS_DIR).as_posix()
    return Page(
        path=rel,
        url=f"{BASE_URL}/{rel.removesuffix('.mdx')}",
        title=str(meta.get("title", "")),
        subtitle=str(meta.get("subtitle", "")),
        description=str(meta.get("description", "")),
        intro=intro,
        sections=sections,
    )


def parse_all() -> list[Page]:
    return [parse_page(f) for f in sorted(DOCS_DIR.rglob("*.mdx"))]


def main() -> None:
    pages = parse_all()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w") as f:
        for p in pages:
            f.write(json.dumps(asdict(p)) + "\n")
    n_sec = sum(len(p.sections) for p in pages)
    n_sub = sum(len(s.subsections) for p in pages for s in p.sections)
    print(f"Parsed {len(pages)} pages -> {n_sec} sections, {n_sub} subsections -> {OUT_FILE}")


if __name__ == "__main__":
    main()
