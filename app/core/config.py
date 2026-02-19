from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    api_key: str
    api_version: str
    gpt_deployment: str
    embedding_deployment: str
    endpoint: str
    qdrant_url: str
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    embedding_size: int = 384

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

settings = Settings()
