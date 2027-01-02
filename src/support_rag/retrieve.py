"""Phase 2: hybrid retrieval.

  vector search (meaning)  ┐
                           ├─ reciprocal rank fusion ─ rerank ─ dedupe by node ─ expand to parent
  keyword search (exact)   ┘

Vectors catch paraphrases ("can't log in" ~ "sign-in fails"); keywords catch exact
tokens embeddings blur (PGRST121 vs PGRST122, config names, function names).
"""

import argparse
import re
import time
from dataclasses import dataclass, field

import psycopg
from langsmith import traceable

from support_rag.config import settings
from support_rag.embed import embed_query
from support_rag.rerank import rerank
from support_rag.store import connect

RRF_K = 60  # standard constant: damps the gap between rank 1 and rank 2

COLUMNS = "id, node_id, parent_id, level, text, embed_text, metadata"

VECTOR_SQL = f"""
SELECT {COLUMNS} FROM chunks
WHERE (%(category)s::text IS NULL OR metadata->>'category' = %(category)s)
ORDER BY embedding <=> %(qvec)s::vector
LIMIT %(k)s
"""

# plainto_tsquery ANDs every word, so a full question rarely matches anything.
# Swapping & for | makes it OR; ts_rank_cd still ranks chunks with more (and rarer) matches first.
KEYWORD_SQL = f"""
WITH q AS (
    SELECT NULLIF(replace(plainto_tsquery('english', %(query)s)::text, '&', '|'), '')::tsquery AS tsq
)
SELECT {COLUMNS} FROM chunks, q
WHERE q.tsq IS NOT NULL AND tsv @@ q.tsq
  AND (%(category)s::text IS NULL OR metadata->>'category' = %(category)s)
ORDER BY ts_rank_cd(tsv, q.tsq) DESC
LIMIT %(k)s
"""

# ts_rank has no IDF: in an OR query, chunks full of common words ("error", "code") outrank the one
# chunk holding a rare code like PGRST122. So identifiers get their own exact-phrase search.
IDENTIFIER = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*[\d_])\w{3,}\b")  # letters + digit/underscore: PGRST122, user_deleted
IDENTIFIER_SQL = f"""
WITH q AS (
    SELECT string_agg(phraseto_tsquery('english', t)::text, ' | ')::tsquery AS tsq
    FROM unnest(%(idents)s::text[]) AS t
)
SELECT {COLUMNS} FROM chunks, q
WHERE tsv @@ q.tsq
  AND (%(category)s::text IS NULL OR metadata->>'category' = %(category)s)
ORDER BY ts_rank_cd(tsv, q.tsq) DESC
LIMIT %(k)s
"""

NODE_TEXT_SQL = """
SELECT node_id, string_agg(text, E'\\n\\n' ORDER BY (metadata->>'part')::int)
FROM chunks WHERE node_id = ANY(%s) GROUP BY node_id
"""


@dataclass
class Hit:
    id: str
    node_id: str
    parent_id: str | None
    level: str
    text: str
    embed_text: str
    metadata: dict
    score: float = 0.0  # RRF score, replaced by the reranker's score after reranking
    found_by: list[str] = field(default_factory=list)  # "vector" and/or "keyword"
    context: str = ""  # the whole node (all its parts) -> what the LLM will read
    parent_context: str = ""  # the parent node -> the wider picture around a small hit


def rrf(ranked_lists: dict[str, list[Hit]], k: int = RRF_K) -> list[Hit]:
    """Reciprocal rank fusion: score = sum of 1/(k + rank) over each list a chunk appears in.

    Uses ranks only, so we never compare a cosine distance with a ts_rank number."""
    merged: dict[str, Hit] = {}
    for name, hits in ranked_lists.items():
        for rank, h in enumerate(hits, 1):
            m = merged.setdefault(h.id, h)
            m.score += 1 / (k + rank)
            m.found_by.append(name)
    return sorted(merged.values(), key=lambda h: h.score, reverse=True)


def _fetch(conn: psycopg.Connection, sql: str, params: dict) -> list[Hit]:
    return [Hit(*row) for row in conn.execute(sql, params).fetchall()]


def _traced_fetch(name: str, conn: psycopg.Connection, sql: str, params: dict) -> list[Hit]:
    return traceable(name=name, run_type="retriever")(_fetch)(conn, sql, params)


@traceable(name="rrf_fusion")
def fuse(**ranked: list[Hit]) -> list[Hit]:
    return rrf({name: hits for name, hits in ranked.items() if hits})


def identifiers(query: str) -> list[str]:
    return list(dict.fromkeys(IDENTIFIER.findall(query)))


@traceable(name="expand_to_parent")
def expand(conn: psycopg.Connection, hits: list[Hit]) -> None:
    """Fill context (whole node) and parent_context (parent node) in one query."""
    ids = list({h.node_id for h in hits} | {h.parent_id for h in hits if h.parent_id})
    texts = dict(conn.execute(NODE_TEXT_SQL, (ids,)).fetchall())
    for h in hits:
        h.context = texts.get(h.node_id, h.text)
        h.parent_context = texts.get(h.parent_id, "") if h.parent_id else ""


@traceable(run_type="retriever", name="hybrid_search")
def search(query: str, k: int = 5, category: str | None = None, use_rerank: bool = True,
           conn: psycopg.Connection | None = None) -> list[Hit]:
    n = settings.candidates_per_retriever
    own = conn is None
    conn = conn or connect()
    try:
        idents = identifiers(query)
        params = {"query": query, "qvec": str(embed_query(query)), "category": category, "k": n, "idents": idents}
        fused = fuse(
            vector=_traced_fetch("vector_search", conn, VECTOR_SQL, params),
            keyword=_traced_fetch("keyword_search", conn, KEYWORD_SQL, params),
            identifier=_traced_fetch("identifier_search", conn, IDENTIFIER_SQL, params) if idents else [],
        )
        m = settings.rerank_top_n
        ranked = rerank(query, fused[:m]) + fused[m:] if use_rerank else fused
        if idents:  # the cross-encoder can't tell PGRST102 from PGRST122: an exact code match goes first
            has = lambda h: any(re.search(rf"\b{re.escape(i)}\b", h.text, re.I) for i in idents)
            ranked = sorted(ranked, key=lambda h: not has(h))  # stable: reranker order kept in each group

        top, seen = [], set()
        for h in ranked:  # several parts of one node can match: keep the best, the context has all parts
            if h.node_id not in seen:
                seen.add(h.node_id)
                top.append(h)
            if len(top) == k:
                break
        expand(conn, top)
        return top
    finally:
        if own:
            conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Search the docs.")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--category", help="e.g. auth, database, storage, realtime")
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    hits = search(args.query, args.k, args.category, not args.no_rerank)
    print(f"{len(hits)} hits in {time.monotonic() - t0:.2f}s\n")
    for i, h in enumerate(hits, 1):
        print(f"{i}. [{h.score:.3f}] {h.level:<10} {'+'.join(h.found_by):<14} {h.metadata['url']}")
        print(f"   {' > '.join(h.metadata['heading_path'])}")
        print(f"   {h.text[:160].replace(chr(10), ' ')}\n")


if __name__ == "__main__":
    main()
