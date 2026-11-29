"""API input and artifact response contracts."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Brief = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=6000)]


class RunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    brief: Brief
    min_cases: int = Field(default=20, ge=20, le=160)
    max_iters: int = Field(default=1, ge=0, le=3)
    judge_mode: Literal["deterministic", "llm"] = "deterministic"
    runtime_seconds: int | None = Field(default=None, ge=1, le=86400)
    max_llm_calls: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    request_timeout: float | None = Field(default=None, ge=0.1, le=3600)
    structured_citations: bool = False
    interactive_intake: bool = False
    human_checkpoint: bool = False

    @field_validator("brief")
    @classmethod
    def valid_brief(cls, value: str) -> str:
        if any(ord(character) < 32 and character not in "\r\n\t" for character in value):
            raise ValueError("The brief contains an unsupported control character.")
        return value


class Artifact(BaseModel):
    state: Literal["available", "missing", "unreadable"]
    data: Any = None

class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
