"""The whole ingestion pipeline in one command: fetch -> parse -> enrich -> chunk -> embed -> store.

Re-runs are cheap: unchanged chunks (same id + content_hash) are skipped, chunks that
no longer exist are deleted, so the table always mirrors the current docs.
"""

import argparse
import time

from support_rag import enrich, fetch, store
from support_rag.chunk import build_chunks
from support_rag.config import settings
from support_rag.embed import embed_documents
from support_rag.parse import parse_all

BATCH = 256  # embed + commit in batches: a crash mid-run keeps finished batches


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest the Supabase docs into Postgres.")
    ap.add_argument("--skip-fetch", action="store_true", help="use the docs already on disk")
    ap.add_argument("--skip-enrich", action="store_true", help="don't call the LLM for page summaries")
    args = ap.parse_args()
    t0 = time.monotonic()

    if not args.skip_fetch:
        print(f"[1/5] fetch: {len(list(fetch.fetch().rglob('*.mdx')))} pages on disk")
    if args.skip_enrich or not settings.gemini_api_key:
        print("[2/5] enrich: skipped" + ("" if args.skip_enrich else " (GEMINI_API_KEY not set)"))
    else:
        print("[2/5] enrich:")
        enrich.enrich([p for p in parse_all() if p.intro or p.sections])

    print("[3/5] chunk:")
    chunks = build_chunks()

    with store.connect() as conn:
        store.create_schema(conn)
        conn.commit()
        old = store.existing_hashes(conn)
        todo = [c for c in chunks if old.get(c.id) != c.metadata["content_hash"]]
        same = [c for c in chunks if old.get(c.id) == c.metadata["content_hash"]]
        stale = list(old.keys() - {c.id for c in chunks})
        print(f"[4/5] embed: {len(same)} unchanged, {len(todo)} new or changed")
        print(f"  metadata refreshed on {store.refresh(conn, same)} unchanged rows")
        conn.commit()

        for i in range(0, len(todo), BATCH):
            batch = todo[i : i + BATCH]
            store.upsert(conn, batch, embed_documents([c.embed_text for c in batch]))
            conn.commit()
            print(f"  stored {min(i + BATCH, len(todo))}/{len(todo)}")

        store.delete(conn, stale)
        conn.commit()
        total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"[5/5] store: deleted {len(stale)} stale, {total} chunks in Postgres ({time.monotonic() - t0:.0f}s)")


if __name__ == "__main__":
    main()
