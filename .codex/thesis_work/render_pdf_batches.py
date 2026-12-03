from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = ROOT / ".codex" / "thesis_work" / "pdf_batches"
PAGE_DIR = ROOT / ".codex" / "thesis_work" / "page_pngs"
SHEET_DIR = ROOT / ".codex" / "thesis_work" / "contact_sheets"


def render_pages() -> list[Path]:
    PAGE_DIR.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    page_number = 1
    for pdf_path in sorted(PDF_DIR.glob("pages-*.pdf")):
        with pymupdf.open(pdf_path) as document:
            for page in document:
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False)
                output = PAGE_DIR / f"page-{page_number:03d}.png"
                pixmap.save(output)
                outputs.append(output)
                page_number += 1
    if len(outputs) != 79:
        raise RuntimeError(f"Expected 79 rendered pages, found {len(outputs)}")
    return outputs


def create_contact_sheets(pages: list[Path]) -> None:
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    page_width = 620
    gap = 36
    label_height = 34
    for offset in range(0, len(pages), 4):
        group = pages[offset : offset + 4]
        loaded: list[Image.Image] = []
        for page_path in group:
            image = Image.open(page_path).convert("RGB")
            height = round(image.height * page_width / image.width)
            loaded.append(image.resize((page_width, height), Image.Resampling.LANCZOS))

        page_height = max(image.height for image in loaded)
        sheet = Image.new(
            "RGB",
            (page_width * 2 + gap * 3, (page_height + label_height) * 2 + gap * 3),
            "#d9d9d9",
        )
        draw = ImageDraw.Draw(sheet)
        for index, image in enumerate(loaded):
            row, column = divmod(index, 2)
            x = gap + column * (page_width + gap)
            y = gap + row * (page_height + label_height + gap)
            number = offset + index + 1
            draw.text((x, y), f"Physical page {number}", fill="black")
            sheet.paste(image, (x, y + label_height))

        first = offset + 1
        last = offset + len(group)
        sheet.save(SHEET_DIR / f"contact-{first:03d}-{last:03d}.png", quality=95)


def main() -> None:
    pages = render_pages()
    create_contact_sheets(pages)
    print(f"Rendered {len(pages)} pages and {(len(pages) + 3) // 4} contact sheets")


if __name__ == "__main__":
    main()
