from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / ".codex" / "thesis_work" / "latest-preview.pdf"
PAGE_DIR = ROOT / ".codex" / "thesis_work" / "latest_page_pngs"
SHEET_DIR = ROOT / ".codex" / "thesis_work" / "latest_contact_sheets"


def main() -> None:
    PAGE_DIR.mkdir(parents=True, exist_ok=True)
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    pages: list[Path] = []
    with pymupdf.open(PDF) as document:
        for index, page in enumerate(document, start=1):
            output = PAGE_DIR / f"page-{index:03d}.png"
            page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False).save(output)
            pages.append(output)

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
            draw.text((x, y), f"Physical page {offset + index + 1}", fill="black")
            sheet.paste(image, (x, y + label_height))
        first = offset + 1
        last = offset + len(group)
        sheet.save(SHEET_DIR / f"contact-{first:03d}-{last:03d}.png")

    print(f"Rendered {len(pages)} pages and {(len(pages) + 3) // 4} contact sheets")


if __name__ == "__main__":
    main()
