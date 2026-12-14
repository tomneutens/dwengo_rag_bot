"""All configuration in one place. Every field can be set with an environment variable
of the same name in upper case, prefixed with ``RAG_`` (or in a ``.env`` file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # --- content sources ---
    content_repo_url: str = "https://github.com/dwengovzw/learning_content"
    content_dir: Path = Path("./learning_content")
    notebooks_repo_url: str = "https://github.com/dwengovzw/PythonNotebooks"
    notebooks_dir: Path = Path("./python_notebooks")
    sync_repos: bool = False
    object_dirs: list[str] = ["nederlands", "english", "français", "deutsch"]
    excluded_path_dirs: list[str] = ["old"]
    # Objects that no learning path refers to cannot be linked on dwengo.org.
    include_orphan_objects: bool = False
    min_object_chars: int = 80
    notebook_max_bytes: int = 20_000_000

    # --- links ---
    path_url: str = "https://dwengo.org/learning-path.html?hruid={hruid}&language={language}"
    notebook_url: str = "https://kiks.ilabt.imec.be/hub/tmplogin?id={id}"

    # --- index ---
    index_dir: Path = Path("./index")
    chunk_max_tokens: int = 800
    chunk_target_tokens: int = 550
    dense_enabled: bool = True
    embed_model: str = "BAAI/bge-m3"
    embed_query_prefix: str = ""
    embed_doc_prefix: str = ""
    embed_batch_size: int = 16
    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_max_chars: int = 3000
    rerank_max_length: int = 1024  # tokens per (question, passage) pair; capped at the model's limit
    device: str = "auto"  # auto | cuda | cpu

    # --- retrieval ---
    default_language: str = "nl"
    candidates_per_retriever: int = 40
    rerank_candidates: int = 30
    top_k: int = 6
    min_rerank_score: float = 0.15
    doc_token_budget: int = 1500
    # Sources + history + answer must fit one llama-server slot (LLM_CTX / LLM_PARALLEL = 16k).
    context_token_budget: int = 6000

    # --- LLM (any OpenAI-compatible server; llama-server in production) ---
    llm_base_url: str = "http://localhost:8080/v1"
    llm_model: str = "qwen4"
    llm_api_key: str = ""
    llm_timeout_s: float = 180.0
    answer_reasoning_effort: str = "low"  # xhigh | high | low | off
    answer_max_tokens: int = 4096  # includes the model's reasoning tokens
    rewrite_max_tokens: int = 120
    history_messages: int = 6
    history_message_chars: int = 1500

    # --- API ---
    admin_api_key: str = ""
    # Per client address. A whole class often shares one school address, so keep this generous.
    rate_limit_per_minute: int = 60
    max_question_chars: int = 2000
    log_dir: Path = Path("./logs")


@lru_cache
def get_settings() -> Settings:
    return Settings()
