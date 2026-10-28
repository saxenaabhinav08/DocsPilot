"""Request and response shapes for the grounded ask API."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Question and optional corpus filter for `/v1/ask`."""

    query: str = Field(min_length=1)
    sources: list[str] | None = None
