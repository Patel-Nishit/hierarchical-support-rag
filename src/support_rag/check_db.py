"""Step 0 smoke test: can we reach Postgres, and is pgvector available?"""

import psycopg

from support_rag.config import settings


def main() -> None:
    with psycopg.connect(settings.database_url) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        pg = conn.execute("SHOW server_version").fetchone()[0]
        vec = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()[0]
        # Distance between two tiny vectors proves the extension actually works.
        dist = conn.execute("SELECT '[1,0]'::vector <=> '[0,1]'::vector").fetchone()[0]
    assert dist == 1.0, dist
    print(f"Postgres {pg} OK, pgvector {vec} OK, cosine distance test passed")


if __name__ == "__main__":
    main()
