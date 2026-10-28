"""Request and response shapes for the grounded ask API."""

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    """Question and optional corpus filter for `/v1/ask`."""

    query: str = Field(min_length=1)
    sources: list[str] | None = None

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        """Reject whitespace-only input and normalize surrounding whitespace."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("query must contain non-whitespace text")
        return normalized
