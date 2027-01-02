from pydantic_settings import BaseSettings, SettingsConfigDict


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


settings = Settings()
