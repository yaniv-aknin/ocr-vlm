from dataclasses import dataclass
from pathlib import Path

import typer

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


@dataclass(frozen=True)
class PageBatch:
    """A contiguous batch of target pages with optional leading/trailing context pages."""

    index: int
    total_batches: int
    target_pages: list[int]
    leading_context: list[int]
    trailing_context: list[int]

    def all_pages(self) -> list[int]:
        """Return leading context, target, and trailing context pages in order."""
        return self.leading_context + self.target_pages + self.trailing_context

    def format_pages(self) -> str:
        if len(self.target_pages) == 1:
            return f"page {self.target_pages[0]}"
        return f"pages {self.target_pages[0]}-{self.target_pages[-1]}"

    def format_context(self) -> str:
        parts = []
        if self.leading_context:
            parts.append(f"leading={self.leading_context}")
        if self.trailing_context:
            parts.append(f"trailing={self.trailing_context}")
        return ", ".join(parts) if parts else "none"


def list_page_images(input_dir: Path) -> list[Path]:
    """Return sorted image files from ``input_dir``."""
    return sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name,
    )


def parse_pages_spec(spec: str, total_pages: int) -> list[int]:
    """Parse a 1-indexed page specification (e.g. '1-40' or '1,3,5-40') into sorted page numbers."""
    selected: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            raise typer.BadParameter(f"Empty page entry in '{spec}'.")
        if "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2 or not pieces[0].strip().isdigit() or not pieces[1].strip().isdigit():
                raise typer.BadParameter(f"Invalid page range '{part}'.")
            start, end = int(pieces[0].strip()), int(pieces[1].strip())
            if start < 1 or end > total_pages or start > end:
                raise typer.BadParameter(
                    f"Page range '{part}' out of bounds (1-{total_pages})."
                )
            selected.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise typer.BadParameter(f"Invalid page number '{part}'.")
            page = int(part)
            if page < 1 or page > total_pages:
                raise typer.BadParameter(f"Page {page} out of bounds (1-{total_pages}).")
            selected.add(page)
    return sorted(selected)


def group_contiguous(pages: list[int]) -> list[list[int]]:
    """Group sorted page numbers into contiguous runs."""
    if not pages:
        return []
    groups: list[list[int]] = [[pages[0]]]
    for p in pages[1:]:
        if p == groups[-1][-1] + 1:
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


def build_batches(
    target_pages: list[int],
    total_images: int,
    batch_size: int,
    context: int,
) -> list[PageBatch]:
    """Split target pages into contiguous batches with optional context windows."""
    raw_batches: list[list[int]] = []
    for run in group_contiguous(target_pages):
        for i in range(0, len(run), batch_size):
            raw_batches.append(run[i : i + batch_size])

    total_batches = len(raw_batches)
    batches: list[PageBatch] = []
    for idx, chunk in enumerate(raw_batches, start=1):
        start_p, end_p = chunk[0], chunk[-1]
        leading = list(range(max(1, start_p - context), start_p)) if context > 0 else []
        trailing = (
            list(range(end_p + 1, min(total_images, end_p + context) + 1)) if context > 0 else []
        )
        batches.append(
            PageBatch(
                index=idx,
                total_batches=total_batches,
                target_pages=chunk,
                leading_context=leading,
                trailing_context=trailing,
            )
        )
    return batches


def format_page_ranges(pages: list[int]) -> str:
    """Format sorted page numbers into compact range strings (e.g. '1-3, 5')."""
    return ", ".join(
        f"{g[0]}-{g[-1]}" if len(g) > 1 else str(g[0]) for g in group_contiguous(pages)
    )
