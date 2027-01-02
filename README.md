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

## Retrieval

```
question -> vector search (bge, HNSW)  ┐
         -> keyword search (tsvector)  ┴ reciprocal rank fusion -> cross-encoder rerank (top 20)
         -> dedupe by node -> expand to full node + parent node for context
```

Keyword search catches exact tokens embeddings blur (`PGRST121` vs `PGRST122`). If the
cross-encoder fails to load, reranking falls back to a Gemini batch scorer, then to the fused order.

Early check on 13 hand-picked support questions (full eval set comes later):

| Mode | Top-1 | Top-5 | MRR | Median latency (CPU) |
|---|---|---|---|---|
| Vector only | 9/13 | 10/13 | 0.73 | 72 ms |
| Hybrid (RRF) | 8/13 | 12/13 | 0.77 | 126 ms |
| Hybrid + MiniLM rerank | 9/13 | 13/13 | 0.81 | 2.3 s |

`BAAI/bge-reranker-base` scored lower (MRR 0.73-0.76) and was 3-6x slower, so the smaller MiniLM cross-encoder is the default.

## Chat pipeline (LangGraph)

```
rewrite ─> retrieve ─┬─ top score >= 1.5 ─> answer ─┬─ grounded, valid citations ─> reply
  (LLM)    (hybrid)  │                     (LLM)    └─ not answerable ──────┐
                     └─ top score <  1.5 ───────────────────────────────> clarify (no LLM)
```

- **rewrite**: follow-up to standalone question, typo fix, topic-shift flag (structured output)
- **retrieve**: vector + keyword + exact-identifier search, RRF, cross-encoder rerank, parent expansion
- **guardrail**: reranker-score gate before the LLM; after it, the model's `answerable` flag and
  citation check (invented source numbers are dropped). Off-topic (< -3) gets an out-of-scope reply.
- **memory**: LangGraph `PostgresSaver` in the same database; `--thread` resumes a conversation
- **tracing**: LangSmith via LangChain plus `@traceable` on search, fusion, rerank and expansion
- **degrades, never crashes**: LLM down or out of quota -> links to the best matching docs

```bash
uv run chat                                  # interactive
uv run chat --thread demo "what does error PGRST122 mean"
uv run chat --thread demo "how do I fix it?"  # follow-up, resolved from saved history
```

## Evaluation

`evals/golden.jsonl` has 55 hand-written questions: 45 answerable, 3 from each docs area plus error-code and identifier
questions, each labelled with the section that answers it, and 10 that the docs can't answer (other products, chit-chat, "help").
Questions are phrased the way users type them, typos included, not copied from headings.

**Retrieval** (`uv run eval-retrieval`, no LLM, about 1 minute):

| | section hit@1 | section hit@5 | section MRR | page hit@5 |
|---|---|---|---|---|
| hybrid (vector + keyword + identifier, RRF) | 0.38 | 0.71 | 0.49 | 0.89 |
| + cross-encoder rerank | **0.62** | **0.96** | **0.74** | **0.98** |

The reranker costs about 1.4 s per query and lifts section hit@5 by 25 points. The eval also found two bugs, both now fixed:
- Headings that contain links, such as `### ... with [pg_cron](/docs/...)`, produced broken anchors.
- "How do I reset my Gmail password" scored 5.8 against Supabase's password-reset docs, high enough to get past the score gate. The rewrite step now also flags off-topic questions, and those skip search entirely.

**End to end** (`uv run eval-rag`): runs every question through the LangGraph pipeline, then scores:
- route accuracy (answers the answerable questions, refuses the rest) and citation accuracy, with no LLM;
- RAGAS faithfulness, answer relevancy and context recall, judged by a different Gemini model than the one answering.

Answers are saved before judging, so `--judge-only` can re-score them after a quota cutoff without regenerating.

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
uv run search "what is PGRST122"
uv run eval-retrieval    # retrieval metrics on evals/golden.jsonl
uv run eval-rag          # end-to-end + RAGAS (uses Gemini quota)
uv run pytest
```
