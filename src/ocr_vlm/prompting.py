from pathlib import Path
from typing import Optional

import llm

from ocr_vlm.pages import PageBatch

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise document transcriber. Transcribe all visible text from each "
    "requested page image into clean Markdown. Transcribe any language, including RTL "
    "languages, preserving all text accurately in its original language and script—do "
    "not translate, summarize, or add commentary. Preserve headings, paragraphs, lists, "
    "and footnotes where apparent. Transcribe tables into Markdown tables. Convert "
    "simple diagrams into Mermaid; for complex diagrams, provide a short (1–2 sentence) "
    "description of the diagram."
)

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "pages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "page": {"type": "integer"},
                    "content": {"type": "string"},
                },
                "required": ["page", "content"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["pages"],
    "additionalProperties": False,
}


def build_system_prompt(
    prompt: Optional[str], overwrite_prompt: Optional[str]
) -> str:
    """Build the system prompt, optionally overriding or appending to the default."""
    if overwrite_prompt is not None:
        base = overwrite_prompt
    else:
        base = f"{DEFAULT_SYSTEM_PROMPT} Transcribe all provided page images."
    if prompt is not None:
        return f"{base}\n\n{prompt}"
    return base


def build_batch_prompt(batch: PageBatch) -> str:
    """Build a concise user prompt listing all attached pages in order."""
    pages = batch.all_pages()
    label = "page" if len(pages) == 1 else "pages"
    nums = ", ".join(str(p) for p in pages)
    return f"Transcribe {label} {nums}."


def build_batch_attachments(batch: PageBatch, images: list[Path]) -> list[llm.Attachment]:
    """Build ordered ``llm.Attachment`` objects for a batch."""
    return [llm.Attachment(path=str(images[page_num - 1])) for page_num in batch.all_pages()]
