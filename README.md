# hierarchical-support-rag
Support chatbot that answers only from cited docs. Hierarchical chunking, hybrid search, reranking, and evals in CI.

Dataset: the [Supabase guides](https://github.com/supabase/supabase/tree/master/apps/docs/content/guides) (Apache-2.0), fetched at ingest time and never committed.

## Ingestion pipeline

```
fetch  -> sparse git clone of 629 MDX guide pages + shared partials
parse  -> frontmatter, partials inlined, JSX stripped, page / ## / ### tree with citation anchors
enrich -> Gemini: page summary + which bold-bullet terms are real definitions (cached, optional)
chunk  -> 4 levels (page, section, subsection, term) with parent links and metadata
embed  -> BAAI/bge-small-en-v1.5, local on CPU, normalized 384-dim vectors
store  -> Postgres + pgvector (HNSW) + tsvector (GIN); upsert by id, skip unchanged, delete stale
```

## Run it

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and Postgres 16 with pgvector.

```bash
sudo apt install -y postgresql-16-pgvector
sudo -u postgres psql -c "CREATE USER rag WITH PASSWORD 'rag';" -c "CREATE DATABASE support_rag OWNER rag;"
sudo -u postgres psql -d support_rag -c "CREATE EXTENSION IF NOT EXISTS vector;"

cp .env.example .env     # add GEMINI_API_KEY for page summaries (optional)
uv sync
uv run check-db          # Postgres + pgvector smoke test
uv run ingest            # full pipeline; re-runs only embed what changed
uv run pytest
```
