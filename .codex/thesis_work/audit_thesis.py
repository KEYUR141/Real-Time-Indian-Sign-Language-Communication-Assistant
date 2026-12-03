from __future__ import annotations

import re
import os
from pathlib import Path

from docx import Document


ROOT = Path(__file__).resolve().parents[2]
THESIS = Path(
    os.environ.get(
        "THESIS_AUDIT_PATH",
        ROOT / "clg_final_submission" / "Real-Time_Indian_Sign_Language_Communication_Assistant_Thesis_Final.docx",
    )
)


def mm(value) -> float:
    return round(value.mm, 1)


def main() -> None:
    document = Document(THESIS)
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    table_text = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
    text = "\n".join(paragraphs + table_text)

    required = [
        "Keyur Sherke",
        "GHRUS23011020012",
        "Divya Lonare",
        "GHRUS23011020031",
        "Lucky Dhepe",
        "GHRUS23011020044",
        "Alkesh Soni",
        "GHRUS23011020023",
        "Dr. Rahul Khokale",
    ]
    forbidden = [
        "Divya Ghaghre",
        "GHRUS23011020011",
        "Lucky P",
        "GHRUS23011020013",
        "xxxxxxxx",
        "lorem ipsum",
        "update this field",
        "no table of contents entries found",
        "mechanical engineering",
    ]

    missing = [item for item in required if item.casefold() not in text.casefold()]
    found_forbidden = [item for item in forbidden if item.casefold() in text.casefold()]
    if missing:
        raise AssertionError(f"Missing required text: {missing}")
    if found_forbidden:
        raise AssertionError(f"Found stale or placeholder text: {found_forbidden}")

    sections = []
    for index, section in enumerate(document.sections, start=1):
        sections.append(
            {
                "section": index,
                "page_mm": (mm(section.page_width), mm(section.page_height)),
                "margins_mm": (
                    mm(section.left_margin),
                    mm(section.right_margin),
                    mm(section.top_margin),
                    mm(section.bottom_margin),
                ),
            }
        )
        assert abs(section.page_width.mm - 210) < 1
        assert abs(section.page_height.mm - 297) < 1
        assert abs(section.left_margin.mm - 30) < 1
        assert abs(section.right_margin.mm - 20) < 1
        assert abs(section.top_margin.mm - 30) < 1
        assert abs(section.bottom_margin.mm - 22) < 1

    abstract_index = next(i for i, value in enumerate(paragraphs) if value.strip() == "Abstract")
    contents_index = next(i for i, value in enumerate(paragraphs[abstract_index + 1 :], abstract_index + 1) if value.strip() == "Contents")
    abstract = " ".join(paragraphs[abstract_index + 1 : contents_index])
    abstract_words = len(re.findall(r"\b[\w'-]+\b", abstract))
    assert abstract_words <= 500

    print(f"Thesis: {THESIS}")
    print(f"Sections: {sections}")
    print(f"Paragraphs: {len(document.paragraphs)}")
    print(f"Tables: {len(document.tables)}")
    print(f"Inline images: {len(document.inline_shapes)}")
    print(f"Abstract words: {abstract_words}")
    print("Required names and identifiers: OK")
    print("Stale names and placeholders: none")


if __name__ == "__main__":
    main()
