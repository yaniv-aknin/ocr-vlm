import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import llm

from ocr_vlm.pages import PageBatch
from ocr_vlm.prompting import (
    OUTPUT_SCHEMA,
    build_batch_attachments,
    build_batch_prompt,
)


@dataclass(frozen=True)
class BatchResult:
    """Summary of a completed batch transcription."""

    pages_written: int
    returned_pages: list[int]
    stop_reason: Optional[str]
    response_chars: int


class BatchTranscriptionError(RuntimeError):
    """Error raised when a batch response cannot be parsed or is incomplete."""

    def __init__(
        self,
        message: str,
        *,
        raw_response: str = "",
        stop_reason: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.stop_reason = stop_reason


def _token_limit_kwargs(model: llm.Model, max_tokens: int) -> dict[str, int]:
    """Return the provider-appropriate max token option for ``model``."""
    options_cls = getattr(model, "Options", None)
    fields = getattr(options_cls, "model_fields", {}) if options_cls is not None else {}
    if "max_tokens" in fields:
        return {"max_tokens": max_tokens}
    if "max_output_tokens" in fields:
        return {"max_output_tokens": max_tokens}
    return {}


def _extract_stop_reason(response: llm.Response) -> Optional[str]:
    """Best-effort extraction of stop/finish reason from provider response JSON."""
    data = getattr(response, "response_json", None)
    if not isinstance(data, dict):
        return None
    if data.get("stop_reason"):
        return str(data["stop_reason"])
    if data.get("finish_reason"):
        return str(data["finish_reason"])
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        if choices[0].get("finish_reason"):
            return str(choices[0]["finish_reason"])
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        if candidates[0].get("finishReason"):
            return str(candidates[0]["finishReason"])
    return None


def transcribe_batch(
    model_id: str,
    batch: PageBatch,
    images: list[Path],
    output_dir: Path,
    system_prompt: str,
    max_tokens_per_page: int,
) -> BatchResult:
    """Transcribe a single batch via ``llm`` and write per-page Markdown files."""
    model = llm.get_model(model_id)
    prompt_text = build_batch_prompt(batch)
    attachments = build_batch_attachments(batch, images)
    batch_max_tokens = max_tokens_per_page * len(batch.all_pages())

    response = model.prompt(
        prompt_text,
        system=system_prompt,
        attachments=attachments,
        schema=OUTPUT_SCHEMA,
        **_token_limit_kwargs(model, batch_max_tokens),
    )

    raw_text = response.text()
    stop_reason = _extract_stop_reason(response)

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise BatchTranscriptionError(
            f"Invalid JSON response: {exc}",
            raw_response=raw_text,
            stop_reason=stop_reason,
        ) from exc

    items = parsed if isinstance(parsed, list) else parsed.get("pages", [])

    target_set = set(batch.target_pages)
    results_by_page: dict[int, str] = {}
    for item in items:
        page_num = item["page"]
        if page_num in target_set:
            results_by_page[page_num] = item["content"]

    missing = [p for p in batch.target_pages if p not in results_by_page]
    if missing:
        raise BatchTranscriptionError(
            f"Model omitted target page(s): {missing}",
            raw_response=raw_text,
            stop_reason=stop_reason,
        )

    for page_num in batch.target_pages:
        img_path = images[page_num - 1]
        out_path = output_dir / f"{img_path.stem}.md"
        content = results_by_page[page_num].strip()
        out_path.write_text((content + "\n") if content else "", encoding="utf-8")

    return BatchResult(
        pages_written=len(batch.target_pages),
        returned_pages=sorted(results_by_page),
        stop_reason=stop_reason,
        response_chars=len(raw_text),
    )
