"""Сборка настроек запуска из публичного `service_config.py` и локального `.env`."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sourceqa.service_config import SERVICE_CONFIG, repo_root


class SecretSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_api_key: str | None = None
    together_api_key: str | None = None
    langsmith_api_key: str | None = None


class Settings(BaseModel):
    app_name: str = SERVICE_CONFIG.app_name
    graph_mode: Literal["core", "full"] = SERVICE_CONFIG.graph_mode
    llm_base_url: str | None = SERVICE_CONFIG.llm_base_url
    llm_api_key: str | None = None
    together_api_key: str | None = None
    llm_model: str = SERVICE_CONFIG.llm_model
    embedding_model: str = SERVICE_CONFIG.embedding_model
    qdrant_url: str = SERVICE_CONFIG.qdrant_url
    qdrant_collection: str = SERVICE_CONFIG.qdrant_collection
    langsmith_api_key: str | None = None
    langsmith_tracing: bool = SERVICE_CONFIG.langsmith_tracing
    langsmith_project: str = SERVICE_CONFIG.langsmith_project
    top_k: int = SERVICE_CONFIG.top_k
    chunk_size: int = SERVICE_CONFIG.chunk_size
    chunk_overlap: int = SERVICE_CONFIG.chunk_overlap
    embedding_size: int = SERVICE_CONFIG.embedding_size
    corpus_path: Path = Field(default=SERVICE_CONFIG.corpus_path)
    eval_dataset_path: Path = Field(default=SERVICE_CONFIG.eval_dataset_path)

    @property
    def repo_root(self) -> Path:
        return repo_root()

    @model_validator(mode="after")
    def use_together_key_as_llm_fallback(self) -> Self:
        if not self.llm_api_key and self.together_api_key:
            self.llm_api_key = self.together_api_key
        return self


PUBLIC_ENV_OVERRIDES = {
    "APP_NAME": ("app_name", str),
    "GRAPH_MODE": ("graph_mode", str),
    "LLM_BASE_URL": ("llm_base_url", str),
    "LLM_MODEL": ("llm_model", str),
    "EMBEDDING_MODEL": ("embedding_model", str),
    "QDRANT_URL": ("qdrant_url", str),
    "QDRANT_COLLECTION": ("qdrant_collection", str),
    "LANGSMITH_TRACING": ("langsmith_tracing", bool),
    "LANGSMITH_PROJECT": ("langsmith_project", str),
    "TOP_K": ("top_k", int),
    "CHUNK_SIZE": ("chunk_size", int),
    "CHUNK_OVERLAP": ("chunk_overlap", int),
    "EMBEDDING_SIZE": ("embedding_size", int),
    "CORPUS_PATH": ("corpus_path", Path),
    "EVAL_DATASET_PATH": ("eval_dataset_path", Path),
}


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _public_overrides_from_environment() -> dict:
    overrides = {}
    for env_name, (field_name, caster) in PUBLIC_ENV_OVERRIDES.items():
        if env_name not in os.environ:
            continue
        raw_value = os.environ[env_name].strip()
        if raw_value == "":
            overrides[field_name] = None if field_name == "llm_base_url" else raw_value
            continue
        if caster is bool:
            overrides[field_name] = _parse_bool(raw_value)
        else:
            overrides[field_name] = caster(raw_value)
    return overrides


def load_settings(*, env_file: str | Path | None = ".env") -> Settings:
    secrets = SecretSettings(_env_file=env_file)
    return Settings(
        **_public_overrides_from_environment(),
        llm_api_key=secrets.llm_api_key,
        together_api_key=secrets.together_api_key,
        langsmith_api_key=secrets.langsmith_api_key,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
