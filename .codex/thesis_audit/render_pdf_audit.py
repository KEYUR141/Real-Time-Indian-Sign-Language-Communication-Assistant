from pathlib import Path

import fitz
from PIL import Image, ImageDraw


ROOT = Path(r"D:\Django_Python_Practice\Real-Time-Indian-Sign-Language-Communication-Assistant")
OUT = ROOT / ".codex" / "thesis_audit"
OUT.mkdir(parents=True, exist_ok=True)

PDFS = {
    "thesis": ROOT / "clg_final_submission" / "Final_thesis-1.pdf",
    "guidelines": ROOT
    / "clg_final_submission"
    / "Guidelines and regulations for UG and PG Thesis preparation_1 (1).pdf",
    "template": OUT / "template-preview.pdf",
}


def render_pdf(name: str, path: Path) -> None:
    doc = fitz.open(path)
    page_dir = OUT / f"{name}_pages"
    sheet_dir = OUT / f"{name}_sheets"
    page_dir.mkdir(exist_ok=True)
    sheet_dir.mkdir(exist_ok=True)

    text_parts = []
    rendered = []
    for index, page in enumerate(doc):
        text_parts.append(f"\n===== PAGE {index + 1} =====\n{page.get_text('text')}")
        pix = page.get_pixmap(matrix=fitz.Matrix(1.35, 1.35), alpha=False)
        page_path = page_dir / f"page-{index + 1:03d}.png"
        pix.save(page_path)
        rendered.append(page_path)

    (OUT / f"{name}_text.txt").write_text("".join(text_parts), encoding="utf-8")

    thumb_w = 630
    margin = 28
    label_h = 34
    for start in range(0, len(rendered), 4):
        group = rendered[start : start + 4]
        thumbs = []
        for offset, image_path in enumerate(group):
            im = Image.open(image_path).convert("RGB")
            h = round(im.height * thumb_w / im.width)
            thumbs.append(im.resize((thumb_w, h), Image.Resampling.LANCZOS))
        cell_h = max(im.height for im in thumbs) + label_h
        canvas = Image.new("RGB", (margin * 3 + thumb_w * 2, margin * 3 + cell_h * 2), "#d9d9d9")
        draw = ImageDraw.Draw(canvas)
        for pos, im in enumerate(thumbs):
            row, col = divmod(pos, 2)
            x = margin + col * (thumb_w + margin)
            y = margin + row * (cell_h + margin)
            page_no = start + pos + 1
            draw.text((x, y), f"{name.title()} page {page_no}", fill="black")
            canvas.paste(im, (x, y + label_h))
        end = start + len(group)
        canvas.save(sheet_dir / f"contact-{start + 1:03d}-{end:03d}.png")

    first = doc[0]
    print(
        f"{name}: pages={len(doc)}, width_pt={first.rect.width:.1f}, "
        f"height_pt={first.rect.height:.1f}, text_chars={sum(len(x) for x in text_parts)}"
    )


for pdf_name, pdf_path in PDFS.items():
    render_pdf(pdf_name, pdf_path)
