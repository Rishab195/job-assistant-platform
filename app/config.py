from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # Database
    database_url: str = "sqlite:///./data/dev.db"  # no Postgres needed; Docker overrides with the db service URL

    # LLM
    llm_provider: str = "openai"  # "openai" | "gemini"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    # Optional: any OpenAI-compatible endpoint (Groq, OpenRouter, Mistral, ...)
    openai_base_url: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = 0.2

    # Embeddings (RAG)
    embedding_model: str = "text-embedding-3-small"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    # Job search providers (optional — built-in demo listings without keys)
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    adzuna_country: str = "in"
    jooble_key: str = ""

    # App behaviour
    max_history_messages: int = 12
    upload_dir: str = "data/uploads"
    export_dir: str = "data/exports"
    cors_origins: str = "*"
    max_pdf_bytes: int = 15 * 1024 * 1024  # 15 MB

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
