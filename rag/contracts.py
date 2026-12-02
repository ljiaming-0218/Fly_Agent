"""Public request/response contract and validated model facts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RagError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def check_question(cls, value: str) -> str:
        value.encode("utf-8")
        if not value.strip():
            raise ValueError("问题不能为空")
        return value.strip()


class ManualField(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    label: str
    value: str | None


class Facts(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    record_id: int
    error_code: str
    category: Literal["cloud_error", "hms_alert"]
    fields: list[ManualField]


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    file: str
    sheet: str
    row_start: int
    row_end: int
    sha256: str


class Record(Facts):
    source: Source


class ModelResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    records: list[Facts]


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok", "partial", "not_found", "needs_clarification"]
    question: str
    error_codes: list[str]
    missing_codes: list[str]
    records: list[Record]
    answer: str
    answer_source: Literal["model_validated", "template"]
    warnings: list[str]
