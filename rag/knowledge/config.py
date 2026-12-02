"""Settings isolated from the existing repair-code RAG and model runtime."""

from io import StringIO
import os
from pathlib import Path

from dotenv import dotenv_values
from dotenv.parser import parse_stream
from pydantic import BaseModel, ConfigDict, Field, SecretStr

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]


class KnowledgeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    search_timeout: float = Field(default=30, gt=0, le=120)
    max_concurrent_searches: int = Field(default=4, ge=1, le=32)
    recall_limit: int = Field(default=20, ge=1, le=100)
    result_limit: int = Field(default=5, ge=1, le=20)
    page_size: int = Field(default=25, ge=1, le=50)

    bge_url: str = "http://127.0.0.1:8000"
    bge_model: str = "bge-m3"
    bge_revision: str = "local-bge-m3"
    bge_dimension: int = Field(default=1024, ge=1, le=32768)
    bge_max_tokens: int = Field(default=512, ge=2, le=8192)
    bge_batch_size: int = Field(default=4, ge=1, le=16)
    bge_timeout: float = Field(default=120, gt=0, le=600)
    tokenizer_path: Path = Path("C:/Users/Administrator/Desktop/RAG/BGE/bge-m3/tokenizer.json")
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: SecretStr = SecretStr("")
    milvus_prefix: str = Field(default="web_knowledge", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
    milvus_timeout: float = Field(default=60, gt=0, le=600)
    data_dir: Path = DIRECTORY / "data"


def load_settings(path: Path | None = None) -> KnowledgeSettings:
    path = path if path is not None else DIRECTORY / ".env"
    content = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    for binding in parse_stream(StringIO(content)):
        if binding.error or (binding.key is not None and binding.value is None):
            raise ValueError(f"{path} 第 {binding.original.line} 行格式错误，请使用 KEY=VALUE")
    values = {**os.environ, **{key: value for key, value in
              dotenv_values(stream=StringIO(content), interpolate=False).items() if value is not None}}
    settings = KnowledgeSettings.model_validate({name: values[key]
        for name in KnowledgeSettings.model_fields if (key := "KNOWLEDGE_" + name.upper()) in values})
    for field in ("data_dir", "tokenizer_path"):
        value = getattr(settings, field)
        if not value.is_absolute():
            setattr(settings, field, ROOT / value)
    return settings
