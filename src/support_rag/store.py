"""Step 6: the chunks table in Postgres: pgvector for meaning, tsvector for keywords."""

import json

import psycopg

from support_rag.chunk import Chunk
from support_rag.config import settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id           text PRIMARY KEY,
    node_id      text NOT NULL,
    parent_id    text,
    level        text NOT NULL,
    text         text NOT NULL,
    embed_text   text NOT NULL,
    metadata     jsonb NOT NULL,
    content_hash text NOT NULL,
    embedding    vector({dim}) NOT NULL,
    -- keyword side of hybrid search; Postgres keeps it in sync with embed_text
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', embed_text)) STORED,
    updated_at   timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_node_idx ON chunks (node_id);
CREATE INDEX IF NOT EXISTS chunks_parent_idx ON chunks (parent_id);
CREATE INDEX IF NOT EXISTS chunks_category_idx ON chunks ((metadata->>'category'));
"""

UPSERT = """
INSERT INTO chunks (id, node_id, parent_id, level, text, embed_text, metadata, content_hash, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (id) DO UPDATE SET
    node_id = EXCLUDED.node_id, parent_id = EXCLUDED.parent_id, level = EXCLUDED.level,
    text = EXCLUDED.text, embed_text = EXCLUDED.embed_text, metadata = EXCLUDED.metadata,
    content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding, updated_at = now()
"""


def connect() -> psycopg.Connection:
    return psycopg.connect(settings.database_url)


def create_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.format(dim=int(settings.embedding_dim)))


def existing_hashes(conn: psycopg.Connection) -> dict[str, str]:
    return dict(conn.execute("SELECT id, content_hash FROM chunks").fetchall())


def upsert(conn: psycopg.Connection, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            UPSERT,
            [
                (c.id, c.node_id, c.parent_id, c.level, c.text, c.embed_text,
                 json.dumps(c.metadata), c.metadata["content_hash"], str(v))
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )


# For rows whose embed_text (and so embedding) is unchanged: metadata can still change,
# e.g. has_summary on part 2 of a page whose summary landed in part 1.
REFRESH = """
UPDATE chunks SET node_id = %s, parent_id = %s, level = %s, text = %s, metadata = %s::jsonb, updated_at = now()
WHERE id = %s AND (metadata, text, node_id, parent_id) IS DISTINCT FROM (%s::jsonb, %s, %s, %s)
"""


def refresh(conn: psycopg.Connection, chunks: list[Chunk]) -> int:
    """Update non-embedding columns in place; returns how many rows actually changed."""
    with conn.cursor() as cur:
        changed = 0
        for c in chunks:
            m = json.dumps(c.metadata)
            cur.execute(REFRESH, (c.node_id, c.parent_id, c.level, c.text, m, c.id, m, c.text, c.node_id, c.parent_id))
            changed += cur.rowcount
    return changed


def delete(conn: psycopg.Connection, ids: list[str]) -> None:
    conn.execute("DELETE FROM chunks WHERE id = ANY(%s)", (ids,))
