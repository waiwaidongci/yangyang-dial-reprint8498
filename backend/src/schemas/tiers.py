from typing import Any, Annotated

from pydantic import BaseModel, ConfigDict, Field, constr


class BatchPiece(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    piece_id: Annotated[str, constr(min_length=1, max_length=64)]
    plate_code: Annotated[str, constr(min_length=1, max_length=64)]
    ink_code: Annotated[str, constr(min_length=1, max_length=64)]


class BatchCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    batch_id: Annotated[str, constr(min_length=1, max_length=64)]
    pieces: list[BatchPiece] = Field(min_length=1, max_length=5000)


class PreviewCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    dataset_id: int = Field(gt=0)
    candidates: list[int] | None = Field(default=None, max_length=50)
    incumbent: int | None = Field(default=None, ge=1, le=50)


class ApplicationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    label: str = Field(min_length=2, max_length=140)
    dataset_id: int = Field(gt=0)
    candidates: list[int] | None = Field(default=None, max_length=50)
    batches: list[BatchCreate] = Field(min_length=1, max_length=200)


class UnveilCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    labels: dict[str, int] = Field(min_length=1, max_length=5000)


class ApplicationInfo(BaseModel):
    id: int
    label: str
    status: str
    incumbent_weight: int
    candidate_weight: int
    outcome: str | None
    created_at: str
    completed_at: str | None
    withdrawn_at: str | None
    selection: dict[str, Any]
    batches: list[dict[str, Any]]
    decision: dict[str, Any] | None
