"""Pydantic models shared across CiteWise modules."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A text chunk extracted from a document."""

    content: str = Field(description="The chunk text")
    source_file: str = Field(description="Original file name")
    page: int | None = Field(default=None, description="Page number (PDF) or sheet index")
    chunk_index: int = Field(default=0, description="Position of this chunk in the document")
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class Citation(BaseModel):
    """A citation pointing to a specific chunk in a source document."""

    source_file: str = Field(description="Original file name")
    page: int | None = Field(default=None, description="Page number or sheet index")
    sheet: str | None = Field(
        default=None,
        description="Sheet name for spreadsheet sources",
    )
    snippet: str = Field(description="Verbatim snippet from the retrieved chunk")
    chunk_text: str | None = Field(
        default=None,
        description="Full verbatim text of the cited chunk or result",
    )
    is_web: bool = Field(default=False, description="True if this came from web search")
    url: str | None = Field(default=None, description="URL for web sources")
    table_name: str | None = Field(
        default=None,
        description="DuckDB table name for tabular citations",
    )
    columns_used: list[str] = Field(
        default_factory=list,
        description="Column names referenced for tabular citations",
    )
    sql: str | None = Field(default=None, description="Executed SELECT SQL for tabular citations")


def confidence_label(confidence: float) -> Literal["High", "Medium", "Low"]:
    """Map numeric confidence in [0, 1] to High, Medium, or Low."""
    if confidence >= 0.7:
        return "High"
    if confidence >= 0.4:
        return "Medium"
    return "Low"


class AnswerResult(BaseModel):
    """The final answer returned to the user."""

    question: str = Field(description="The user's original question")
    answer: str = Field(description="The grounded answer text")
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    used_web: bool = Field(default=False, description="Whether web fallback was used")
    trace: list[str] = Field(default_factory=list, description="Nodes executed in the graph")
    route: str = Field(default="", description="Selected workflow route")
    retrieved_count: int = Field(default=0, ge=0, description="Number of chunks retrieved")
    passed_count: int = Field(default=0, ge=0, description="Number of chunks passing grading")
    retries: int = Field(default=0, ge=0, description="Number of query rewrite retries")
    generation_retries: int = Field(
        default=0,
        ge=0,
        description="Number of answer verification retries",
    )
