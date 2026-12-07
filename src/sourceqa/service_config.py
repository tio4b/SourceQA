"""Версионируемая конфигурация сервиса.

Здесь лежат параметры, которые описывают поведение приложения и безопасны для git:
модель, режим графа, размеры chunks, настройки retrieval, Qdrant и LangSmith.
Секреты остаются в `.env` и читаются через `config.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ServiceConfig:
    app_name: str = "SourceQA"
    graph_mode: Literal["core", "full"] = "core"
    llm_base_url: str | None = None
    llm_model: str = "offline-rule-based"
    embedding_model: str = "hash://v1"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "sourceqa_docs"
    langsmith_tracing: bool = False
    langsmith_project: str = "sourceqa-core"
    top_k: int = 4
    chunk_size: int = 500
    chunk_overlap: int = 80
    embedding_size: int = 48
    corpus_path: Path = repo_root() / "data" / "starter_corpus"
    eval_dataset_path: Path = repo_root() / "src" / "sourceqa" / "eval" / "dataset.jsonl"


TOGETHER_BASE_URL = "https://api.together.xyz/v1"
TOGETHER_DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
CLOUD_RU_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
CLOUD_RU_DEFAULT_MODEL = "ai-sage/GigaChat3-10B-A1.8B"


SERVICE_CONFIG = ServiceConfig()
