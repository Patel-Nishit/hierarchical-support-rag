from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All config comes from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    gemini_api_key: str = ""
    # shortcut: model names change often; check Google AI Studio for the current free "flash" model.
    llm_model: str = "gemini-2.5-flash"
    llm_requests_per_minute: int = 10  # stay under the free-tier rate limit


settings = Settings()
