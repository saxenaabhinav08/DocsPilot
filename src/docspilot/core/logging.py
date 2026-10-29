"""Structured JSON logging configuration."""

import json
import logging
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record with timestamp, severity, logger, and message."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        safe_fields = (
            "provider",
            "model",
            "prompt_tokens",
            "completion_tokens",
            "thoughts_tokens",
            "total_tokens",
            "finish_reason",
            "text_chars",
            "retrieval_ms",
            "generate_ms",
            "ttft_ms",
            "cache_hit",
            "top_dense_cosine",
            "top_reranker_score",
            "notional_cost_usd",
            "error_type",
        )
        payload.update(
            {field: getattr(record, field) for field in safe_fields if hasattr(record, field)}
        )
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger to emit structured JSON to stderr."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level.upper())
