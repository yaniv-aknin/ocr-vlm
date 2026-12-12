from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

import llm
import typer
from tqdm import tqdm

from ocr_vlm.pages import (
    PageBatch,
    build_batches,
    format_page_ranges,
    list_page_images,
    parse_pages_spec,
)
from ocr_vlm.prompting import build_batch_prompt, build_system_prompt
from ocr_vlm.transcribe import BatchResult, BatchTranscriptionError, transcribe_batch

app = typer.Typer(add_completion=False, help="Transcribe page images to Markdown using LLM.")


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _print_dry_run(
    system_prompt: str,
    batches: list[PageBatch],
    images: list[Path],
    target_pages: list[int],
    batch_size: int,
    context: int,
    max_tokens: int,
    verbose: bool,
) -> None:
    typer.echo("=== SYSTEM PROMPT ===")
    typer.echo(system_prompt)
    typer.echo("\n=== USER PROMPT (batch 1 preview) ===")
    typer.echo(build_batch_prompt(batches[0]))
    typer.echo("\n=== SUMMARY ===")
    typer.echo(
        f"Pages: {len(target_pages)} ({format_page_ranges(target_pages)}) | "
        f"Batches: {len(batches)} (batch={batch_size}, context={context}, max_tokens/page={max_tokens})"
    )
    if verbose:
        typer.echo(f"\n=== PLANNED BATCHES ({len(batches)}) ===")
        for b in batches:
            typer.echo(
                f"Batch {b.index}/{b.total_batches}: {b.format_pages()} "
                f"(context: {b.format_context()}, max_tokens: {max_tokens * len(b.all_pages())})"
            )


@app.command()
def transcribe(
    input_dir: Path = typer.Option(Path("images"), help="Directory containing page images."),
    output_dir: Path = typer.Option(Path("text_ai"), help="Directory to write .md transcripts."),
    pages: Optional[str] = typer.Option(
        None, help="1-indexed page numbers or ranges (e.g. '1-40' or '1,3,5-40')."
    ),
    prompt: Optional[str] = typer.Option(None, help="Append text to the base system prompt."),
    overwrite_prompt: Optional[str] = typer.Option(
        None, help="Replace the base system prompt."
    ),
    batch: int = typer.Option(5, min=1, help="Number of contiguous pages per API request."),
    context: int = typer.Option(
        0, min=0, help="Extra context pages before and after each batch (not transcribed)."
    ),
    model: str = typer.Option(
        "gpt-6-luna",
        help="LLM model ID or alias (Anthropic, Gemini, OpenAI, or any installed llm plugin).",
    ),
    workers: int = typer.Option(8, min=1, help="Number of concurrent API requests."),
    max_tokens: int = typer.Option(
        4096, min=1, help="Max output tokens per page (multiplied by batch size)."
    ),
    overwrite: bool = typer.Option(False, help="Re-transcribe pages that already have .md files."),
    dry_run: bool = typer.Option(
        False, help="Print rendered prompt and pages to process without calling the API."
    ),
    verbose: bool = typer.Option(
        False,
        help="Disable tqdm and print timestamped batch start/end logs (or planned batches in --dry-run).",
    ),
) -> None:
    if not input_dir.is_dir():
        typer.echo(f"Error: Input directory not found: {input_dir}", err=True)
        raise typer.Exit(code=1)

    images = list_page_images(input_dir)
    if not images:
        typer.echo(f"No images found in {input_dir}", err=True)
        raise typer.Exit(code=1)

    selected_pages = (
        parse_pages_spec(pages, len(images)) if pages is not None else list(range(1, len(images) + 1))
    )

    if overwrite:
        target_pages = selected_pages
    else:
        target_pages = [
            p for p in selected_pages if not (output_dir / f"{images[p - 1].stem}.md").exists()
        ]

    skipped = len(selected_pages) - len(target_pages)
    if skipped:
        typer.echo(f"Skipping {skipped} already-transcribed page(s).")

    if not target_pages:
        typer.echo("No pages to process.")
        return

    batches = build_batches(target_pages, len(images), batch, context)
    system_prompt = build_system_prompt(prompt, overwrite_prompt)

    if dry_run:
        _print_dry_run(system_prompt, batches, images, target_pages, batch, context, max_tokens, verbose)
        return

    try:
        llm.get_model(model)
    except llm.UnknownModelError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    errors: list[tuple[PageBatch, Exception]] = []

    def run_batch(b: PageBatch) -> BatchResult:
        if verbose:
            typer.echo(
                f"[{timestamp()}] START batch {b.index}/{b.total_batches}: "
                f"{b.format_pages()} (context: {b.format_context()})"
            )
        result = transcribe_batch(model, b, images, output_dir, system_prompt, max_tokens)
        if verbose:
            typer.echo(
                f"[{timestamp()}] END   batch {b.index}/{b.total_batches}: "
                f"{b.format_pages()} (context: {b.format_context()}) -> "
                f"{result.pages_written} page(s) written "
                f"(pages={result.returned_pages}, stop_reason={result.stop_reason}, chars={result.response_chars})"
            )
        return result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_batch, b): b for b in batches}
        iterator = as_completed(futures)
        if not verbose:
            iterator = tqdm(iterator, total=len(futures), desc="Transcribing", unit="batch")
        for future in iterator:
            b = futures[future]
            try:
                future.result()
            except Exception as exc:
                if verbose:
                    typer.echo(
                        f"[{timestamp()}] ERROR batch {b.index}/{b.total_batches}: "
                        f"{b.format_pages()} (context: {b.format_context()}) -> {exc}",
                        err=True,
                    )
                    if isinstance(exc, BatchTranscriptionError):
                        typer.echo(
                            f"  stop_reason={exc.stop_reason} | raw_response={exc.raw_response}",
                            err=True,
                        )
                errors.append((b, exc))

    if errors:
        typer.echo(f"\nCompleted with {len(errors)} batch error(s):", err=True)
        for b, exc in errors:
            typer.echo(f"  Batch {b.index} ({b.format_pages()}): {exc}", err=True)
        raise typer.Exit(code=1)


def main() -> None:
    """Entry point for the ocr-vlm CLI."""
    app()
