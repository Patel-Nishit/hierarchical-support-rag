"""Step 4: one Gemini call per page -> a page summary + which bold-bullet "terms" are real definitions.

Results are cached in data/enrich/pages.jsonl, keyed by page path and a hash of the
prompt input, so a re-run only calls the LLM for new or changed pages.
Chunking (step 3) reads this cache; without it, pages just have no summary.
"""

import hashlib
import json
import time
from pathlib import Path

from pydantic import BaseModel, Field

from support_rag.config import settings
from support_rag.parse import Page, parse_all

CACHE_FILE = Path("data/enrich/pages.jsonl")
MAX_INPUT_CHARS = 12_000  # enough of a page to summarise; keeps each call cheap and fast

PROMPT = """You write metadata for a support chatbot's search index over the Supabase docs.

Page: {title}
Outline:
{outline}

Content (may be cut off):
{content}

Candidate terms found as bold bullets on this page:
{terms}

Return:
- summary: 2-4 plain sentences on what this page helps a user do. No marketing words.
- real_terms: indexes of candidates that define a concept a user might ask "what is X?" about.
  Leave out feature lists, UI labels and step names."""


class QuotaExhausted(Exception):
    """The daily free-tier cap is used up. Retrying won't help until it resets."""


def is_daily_quota(e: Exception) -> bool:
    return "429" in str(e) and "PerDay" in str(e)


class PageEnrichment(BaseModel):
    summary: str
    real_terms: list[int] = Field(default_factory=list)


def bold_terms(page: Page) -> list[str]:
    from support_rag.chunk import extract_terms  # local import: chunk imports this module

    texts = [page.intro] + [s.text for s in page.sections] + [c.text for s in page.sections for c in s.subsections]
    return [t for text in texts for t, _, src in extract_terms(text) if src == "bold_list"]


def build_prompt(page: Page) -> str:
    outline = "\n".join(f"- {s.heading}" + "".join(f"\n  - {c.heading}" for c in s.subsections) for s in page.sections)
    content = "\n\n".join([page.intro] + [f"## {s.heading}\n{s.text}" for s in page.sections])[:MAX_INPUT_CHARS]
    terms = "\n".join(f"{i}. {t}" for i, t in enumerate(bold_terms(page))) or "(none)"
    return PROMPT.format(title=page.title, outline=outline or "(none)", content=content, terms=terms)


def load_cache() -> dict[str, dict]:
    if not CACHE_FILE.exists():
        return {}
    rows = [json.loads(line) for line in CACHE_FILE.open()]
    return {r["path"]: r for r in rows}


def call_llm(client, prompt: str, retries: int = 5) -> PageEnrichment:
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=settings.llm_model,
                contents=prompt,
                config={"response_mime_type": "application/json", "response_schema": PageEnrichment},
            )
            return PageEnrichment.model_validate_json(resp.text)  # validate: never trust LLM JSON blindly
        except Exception as e:  # per-minute limits (429) and busy servers (503): back off and retry
            if is_daily_quota(e):
                raise QuotaExhausted(str(e)[:200]) from e
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt * 5
            print(f"  retry in {wait}s: {type(e).__name__}: {str(e)[:100]}")
            time.sleep(wait)
    raise AssertionError("unreachable")


def enrich(pages: list[Page]) -> dict[str, dict]:
    from google import genai

    assert settings.gemini_api_key, "set GEMINI_API_KEY in .env"
    client = genai.Client(api_key=settings.gemini_api_key)
    cache = load_cache()
    todo = []
    for p in pages:
        prompt = build_prompt(p)
        h = hashlib.sha1(prompt.encode()).hexdigest()[:16]
        if cache.get(p.path, {}).get("input_hash") != h:
            todo.append((p, prompt, h))
    print(f"{len(pages) - len(todo)} pages cached, {len(todo)} to summarise with {settings.llm_model}")

    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    gap = 60 / settings.llm_requests_per_minute
    for i, (p, prompt, h) in enumerate(todo, 1):
        start = time.monotonic()
        try:
            out = call_llm(client, prompt)
        except QuotaExhausted:
            # Enrichment is optional: stop here, keep what's cached, let chunk/embed/store run.
            print(f"  daily quota for {settings.llm_model} used up after {i - 1} pages; "
                  f"{len(todo) - i + 1} left for the next run")
            break
        except Exception as e:
            print(f"  skipped {p.path}: {type(e).__name__}: {str(e)[:120]}")  # retried 5 times already
            continue
        terms = bold_terms(p)
        row = {
            "path": p.path,
            "input_hash": h,
            "summary": out.summary.strip(),
            "real_terms": sorted({terms[j] for j in out.real_terms if 0 <= j < len(terms)}),  # drop invented indexes
        }
        cache[p.path] = row
        with CACHE_FILE.open("a") as f:  # append as we go: a crash loses one page, not the whole run
            f.write(json.dumps(row) + "\n")
        print(f"  [{i}/{len(todo)}] {p.path}")
        time.sleep(max(0.0, gap - (time.monotonic() - start)))
    return cache


def main() -> None:
    pages = [p for p in parse_all() if p.intro or p.sections]
    enrich(pages)


if __name__ == "__main__":
    main()
