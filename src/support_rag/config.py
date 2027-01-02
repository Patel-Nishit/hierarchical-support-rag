from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# LangSmith reads LANGSMITH_* from os.environ, so export .env there too (never overrides real env vars).
load_dotenv()


class Settings(BaseSettings):
    """All config comes from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    gemini_api_key: str = ""
    # Tested 2027-01-02: 2.5-flash is closed to new keys (404); 3.5-flash-lite gave the same summary
    # quality as 3.5-flash in 1.1s vs 12.9s. Model names change: list them with client.models.list().
    llm_model: str = "gemini-3.5-flash-lite"
    llm_requests_per_minute: int = 10  # stay under the free-tier rate limit
    # Measured on 13 support questions: MiniLM beat bge-reranker-base on MRR and was 3-6x faster on CPU.
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    candidates_per_retriever: int = 30  # from vector search and from keyword search, each
    rerank_top_n: int = 20  # only the best fused candidates are reranked: ~85 ms each on CPU

    # Chat pipeline. Its own model setting, so chat and enrichment don't share one daily quota.
    chat_model: str = "gemini-3.5-flash-lite"
    # Guardrail on the top reranker score, from 10 answerable vs 10 unanswerable questions:
    # answerable scored 2.5-9.5, off-topic -11 to -4.8, vague ("hello", "it doesn't work") -0.5 to 1.
    # shortcut: calibrated on 20 questions; re-tune on the Phase 5 eval set.
    min_answer_score: float = 1.5  # below: don't call the LLM, ask a clarifying question
    out_of_scope_score: float = -3.0  # below: not a Supabase question at all
    history_turns: int = 6  # messages of history the rewrite step sees

    # RAGAS judge: a different model from the one answering, so it isn't grading its own work
    # and doesn't share its daily quota.
    # 2027-01-02: 3.5/3.6-flash dropped connections after ~280s; 3.7-flash answered in ~20s.
    judge_model: str = "gemini-3.7-flash"


settings = Settings()
