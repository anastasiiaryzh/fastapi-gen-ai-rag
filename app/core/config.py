import ipaddress

from pydantic import BaseModel, Json, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SeedDocument(BaseModel):
    path: str
    source: str
    collection: str


class MineDomain(BaseModel):
    domain: str
    max_pages: int = 10
    source: str

class Settings(BaseSettings):
    api_key: str
    api_version: str
    gpt_deployment: str
    embedding_deployment: str
    embedding_size: int 
    endpoint: str
    qdrant_url: str
    seed_documents: Json[list[SeedDocument]] = []
    mine_domains: Json[list[MineDomain]] = []

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

settings = Settings()
