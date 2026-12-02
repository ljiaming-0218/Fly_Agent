"""Module-local settings; credentials never enter model messages."""

import os
from io import StringIO
from pathlib import Path

from dotenv import dotenv_values
from dotenv.parser import parse_stream
from pydantic import BaseModel, ConfigDict, Field, SecretStr

DIRECTORY = Path(__file__).resolve().parent


class RagSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=3307, ge=1, le=65535)
    database: str = Field(default="maintenance", pattern=r"^[a-zA-Z0-9_]{1,64}$")
    user: str = "maintenance"
    password: SecretStr = SecretStr("")
    connect_timeout: int = Field(default=5, ge=1, le=30)
    query_timeout: int = Field(default=5, ge=1, le=30)
    max_concurrent_queries: int = Field(default=4, ge=1, le=16)


def load_settings(path: Path | None = None) -> RagSettings:
    path = path if path is not None else DIRECTORY / ".env"
    content = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    for binding in parse_stream(StringIO(content)):
        if binding.error or (binding.key is not None and binding.value is None):
            raise ValueError(f"rag/.env 第 {binding.original.line} 行格式错误，请使用 KEY=VALUE")
    values = {**os.environ, **{
        key: value for key, value in dotenv_values(stream=StringIO(content), interpolate=False).items()
        if value is not None
    }}
    return RagSettings.model_validate({
        name: values[key] for name in RagSettings.model_fields
        if (key := "RAG_" + name.upper()) in values
    })
