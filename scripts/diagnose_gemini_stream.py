"""One-shot, non-persisting Gemini SSE diagnostics through the real ask adapter path."""

import argparse
import os
from typing import Any

from fastapi.testclient import TestClient

from docspilot.api.app import app
from docspilot.generation import providers


def _run(question: str) -> None:
    """Print safe per-chunk metadata while one request traverses `/v1/ask`."""
    if not os.environ.get("DOCSPILOT_GENERATION_GEMINI_API_KEY", "").strip():
        raise SystemExit(
            "Export DOCSPILOT_GENERATION_GEMINI_API_KEY in this PowerShell session, then rerun."
        )

    original_loads = providers.json.loads
    chunk_number = 0

    def inspect_json(data: str | bytes | bytearray, *args: Any, **kwargs: Any) -> Any:
        nonlocal chunk_number
        parsed = original_loads(data, *args, **kwargs)
        if isinstance(parsed, dict) and ("candidates" in parsed or "usageMetadata" in parsed):
            chunk_number += 1
            usage = parsed.get("usageMetadata") or {}
            candidates = parsed.get("candidates") or []
            print(
                f"chunk={chunk_number} candidate_count={len(candidates)} "
                f"usageMetadata={{promptTokenCount:{usage.get('promptTokenCount')}, "
                f"candidatesTokenCount:{usage.get('candidatesTokenCount')}, "
                f"thoughtsTokenCount:{usage.get('thoughtsTokenCount')}, "
                f"totalTokenCount:{usage.get('totalTokenCount')}}}"
            )
            for index, candidate in enumerate(candidates):
                content = candidate.get("content")
                parts = content.get("parts") if isinstance(content, dict) else None
                print(
                    f"  candidate={index} finishReason={candidate.get('finishReason')} "
                    f"content_present={content is not None} parts_present={parts is not None}"
                )
                for part_index, part in enumerate(parts or []):
                    text = part.get("text", "")
                    print(
                        f"  part={part_index} thought={part.get('thought', False)} "
                        f"text_chars={len(text) if isinstance(text, str) else 0}"
                    )
        return parsed

    providers.json.loads = inspect_json  # type: ignore[assignment]
    try:
        with TestClient(app) as client:
            response = client.post("/v1/ask", json={"query": question})
        event_names = [
            line.removeprefix("event: ")
            for line in response.text.splitlines()
            if line.startswith("event:")
        ]
        print(f"http_status={response.status_code} events={event_names}")
        if chunk_number == 0:
            print("No Gemini SSE payload was observed; check retrieval, cache, and server logs.")
    finally:
        providers.json.loads = original_loads  # type: ignore[assignment]


def main() -> None:
    """Parse one question and run the non-persisting diagnostic request."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    _run(args.question)


if __name__ == "__main__":
    main()
