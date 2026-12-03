from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import (
    WD_CELL_VERTICAL_ALIGNMENT,
    WD_ROW_HEIGHT_RULE,
    WD_TABLE_ALIGNMENT,
)
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".codex" / "thesis_work"
TEMPLATE = ROOT / "clg_final_submission" / "UG and PG Thesis template (2).docx"
OUTPUT = Path(
    os.environ.get(
        "THESIS_OUTPUT",
        ROOT
        / "clg_final_submission"
        / "Real-Time_Indian_Sign_Language_Communication_Assistant_Thesis_Final.docx",
    )
)
LOGO = WORK / "template_media" / "image1.png"
SYSTEM_DIAGRAM = ROOT / "documents" / "PPT" / "assets" / "isl-recognition-block-diagram.png"
WEBCAM_WORKFLOW = WORK / "workflow_figures" / "webcam-capture-workflow.png"


STUDENTS = [
    ("Keyur Sherke", "GHRUS23011020012"),
    ("Divya Lonare", "GHRUS23011020031"),
    ("Lucky Dhepe", "GHRUS23011020044"),
    ("Alkesh Soni", "GHRUS23011020023"),
]


CHAPTER_SOURCES = {
    1: [],
    2: [],
    3: [
        ROOT / "documents" / "stage 2" / "02-data-collection-report.md",
        ROOT / "documents" / "stage 3" / "01-mediapipe-learning-and-integration.md",
    ],
    4: [
        ROOT / "documents" / "stage 4" / "01-pilot-dataset-and-include50.md",
        ROOT / "documents" / "stage 6" / "02-model-workflows-and-training-terminology.md",
    ],
    5: [
        ROOT / "documents" / "stage 6" / "01-include50-model-benchmark.md",
        ROOT / "documents" / "stage 6" / "03-full-include-model-benchmark.md",
    ],
    6: [],
}


# Only the sections needed to explain the final method and evidence are carried
# into the thesis. The stage documents remain the detailed engineering record.
CONCISE_SECTION_ALLOWLIST = {
    "02-data-collection-report.md": {
        "Dataset identity",
        "Verified local inventory",
        "Manifest verification",
        "INCLUDE-50",
        "Full INCLUDE",
        "What the collected data supports",
    },
    "01-mediapipe-learning-and-integration.md": {
        "Selected Landmark Representation",
        "Detector and Timestamp Decisions",
        "Normalization and Sampling",
        "Archive and Provenance Contract",
    },
    "01-pilot-dataset-and-include50.md": {
        "Extraction Pilot",
        "Dataset Used for the Modelling Milestone",
        "Quality Controls",
        "Limitations",
    },
    "02-model-workflows-and-training-terminology.md": {
        "Shared Input Pipeline",
        "SVM Workflow",
        "LSTM Workflow",
        "Compact Transformer Workflow",
        "Validation, Early Stopping, and Patience",
        "Metrics and Dataset Splits",
    },
    "01-include50-model-benchmark.md": {
        "Dataset and Feature Integrity",
        "Evaluation Protocol",
        "Model Configurations",
        "Validation Results",
        "Test Results",
        "Transformer Test Errors",
        "Why the Transformer Performed Well",
        "Limitations and Interpretation",
        "Reproducibility and Automated Tests",
    },
    "03-full-include-model-benchmark.md": {
        "Benchmark Scope",
        "Locked Results",
        "Transformer Selection",
        "Interpretation",
        "Frozen-Test Decision",
    },
}


class HeadingNumberState:
    def __init__(self, chapter: int) -> None:
        self.chapter = chapter
        self.section = 0
        self.subsection = 0

    def format(self, title: str, level: int) -> str:
        clean = clean_heading_title(title)
        if level == 2:
            self.section += 1
            self.subsection = 0
            return f"{self.chapter}.{self.section} {clean}"
        if level == 3:
            if self.section == 0:
                self.section = 1
            self.subsection += 1
            return f"{self.chapter}.{self.section}.{self.subsection} {clean}"
        return clean


def clean_heading_title(title: str) -> str:
    clean = title.strip()
    if " — " in clean:
        clean = clean.split(" — ", 1)[0].strip()
    clean = {
        "decision": "Stage Decision",
        "completion checklist": "Completion Checklist",
    }.get(clean, clean)
    return clean[:1].upper() + clean[1:] if clean else clean


def add_numbered_heading(
    doc: Document,
    state: HeadingNumberState,
    title: str,
    level: int,
):
    return doc.add_heading(state.format(title, level), level=level)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_table_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=100, start=110, bottom=100, end=110) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color="D9D9D9", size="6") -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = borders.find(qn(f"w:{edge}"))
        if tag is None:
            tag = OxmlElement(f"w:{edge}")
            borders.append(tag)
        tag.set(qn("w:val"), "single")
        tag.set(qn("w:sz"), size)
        tag.set(qn("w:space"), "0")
        tag.set(qn("w:color"), color)


def configure_run(run, size=12, bold=False, italic=False, color="000000") -> None:
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:ascii"), "Times New Roman")
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:hAnsi"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def add_field(paragraph, instruction: str, display_text: str = "") -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._r.extend([begin, instr, separate])
    if display_text:
        text_run = paragraph.add_run(display_text)
        configure_run(text_run, 11)
    end_run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    end_run._r.append(end)


def set_page_number_format(section, fmt: str, start: int | None = None) -> None:
    sect_pr = section._sectPr
    pg_num = sect_pr.find(qn("w:pgNumType"))
    if pg_num is None:
        pg_num = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num)
    pg_num.set(qn("w:fmt"), fmt)
    if start is not None:
        pg_num.set(qn("w:start"), str(start))


def clear_document_body(doc: Document) -> None:
    body = doc._element.body
    sect_pr = body.sectPr
    for child in list(body):
        if child is not sect_pr:
            body.remove(child)


def configure_section(section) -> None:
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Mm(30)
    section.right_margin = Mm(20)
    section.top_margin = Mm(30)
    section.bottom_margin = Mm(22)
    section.header_distance = Mm(12)
    section.footer_distance = Mm(10)


def configure_styles(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Mm(12)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(3)
    pf.widow_control = True

    if "Title" not in styles:
        title = styles.add_style("Title", WD_STYLE_TYPE.PARAGRAPH)
    else:
        title = styles["Title"]
    title.font.name = "Times New Roman"
    title._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    title._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    title.font.size = Pt(22)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for name, size, align in (
        ("Heading 1", 18, WD_ALIGN_PARAGRAPH.CENTER),
        ("Heading 2", 16, WD_ALIGN_PARAGRAPH.LEFT),
        ("Heading 3", 14, WD_ALIGN_PARAGRAPH.LEFT),
        ("Heading 4", 12, WD_ALIGN_PARAGRAPH.LEFT),
    ):
        style = styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.alignment = align
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(18 if name != "Heading 1" else 0)
        style.paragraph_format.space_after = Pt(12)
        style.paragraph_format.first_line_indent = Mm(0)
    styles["Heading 1"].paragraph_format.page_break_before = True
    styles["Heading 1"].paragraph_format.space_before = Mm(35)

    for name, size, left_indent, bold in (
        ("TOC 1", 11, 0, True),
        ("TOC 2", 11, 8, False),
        ("TOC 3", 10, 16, False),
    ):
        if name not in styles:
            toc_style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        else:
            toc_style = styles[name]
        toc_style.font.name = "Times New Roman"
        toc_style._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        toc_style._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        toc_style.font.size = Pt(size)
        toc_style.font.bold = bold
        toc_style.font.color.rgb = RGBColor(0, 0, 0)
        toc_style.paragraph_format.left_indent = Mm(left_indent)
        toc_style.paragraph_format.first_line_indent = Mm(0)
        toc_style.paragraph_format.line_spacing = 1.0
        toc_style.paragraph_format.space_before = Pt(0)
        toc_style.paragraph_format.space_after = Pt(1)
        toc_style.paragraph_format.keep_with_next = False
        toc_style.paragraph_format.widow_control = False

    for list_style_name in ("List Bullet", "List Bullet 2", "List Number", "List Number 2"):
        if list_style_name not in styles:
            list_style = styles.add_style(list_style_name, WD_STYLE_TYPE.PARAGRAPH)
            list_style.base_style = normal

    if "Code" not in styles:
        code = styles.add_style("Code", WD_STYLE_TYPE.PARAGRAPH)
    else:
        code = styles["Code"]
    code.font.name = "Consolas"
    code.font.size = Pt(9)
    code.font.color.rgb = RGBColor(0, 0, 0)
    code.paragraph_format.left_indent = Mm(8)
    code.paragraph_format.first_line_indent = Mm(0)
    code.paragraph_format.line_spacing = 1.0
    code.paragraph_format.space_after = Pt(6)

    if "Caption" in styles:
        caption = styles["Caption"]
    else:
        caption = styles.add_style("Caption", WD_STYLE_TYPE.PARAGRAPH)
    caption.font.name = "Times New Roman"
    caption.font.size = Pt(10)
    caption.font.italic = True
    caption.font.color.rgb = RGBColor(0, 0, 0)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.first_line_indent = Mm(0)
    caption.paragraph_format.keep_with_next = True
    caption.paragraph_format.space_after = Pt(8)


def plain_text(value: str) -> str:
    value = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r"\1 (\2)", value)
    value = value.replace("**", "").replace("`", "")
    value = value.replace("â€“", "-").replace("â€”", "-")
    value = value.replace("â€œ", '"').replace("â€", '"').replace("â€™", "'")
    value = value.replace("â†’", "->").replace("â‰¥", ">=")
    return value.strip()


def add_body_paragraph(doc: Document, text: str, *, indent=True, italic=False) -> None:
    paragraph = doc.add_paragraph(style="Normal")
    paragraph.paragraph_format.first_line_indent = Mm(12 if indent else 0)
    run = paragraph.add_run(plain_text(text))
    configure_run(run, 12, italic=italic)


def add_centered(doc: Document, text: str, size=12, bold=False, space_after=8) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Mm(0)
    paragraph.paragraph_format.space_after = Pt(space_after)
    run = paragraph.add_run(text)
    configure_run(run, size, bold=bold)


def add_bullet(doc: Document, text: str, level=0) -> None:
    paragraph = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    paragraph.paragraph_format.left_indent = Mm(8 + level * 6)
    paragraph.paragraph_format.first_line_indent = Mm(-4)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    run = paragraph.add_run(plain_text(text))
    configure_run(run, 12)


def add_numbered(doc: Document, text: str, level=0) -> None:
    paragraph = doc.add_paragraph(style="List Number" if level == 0 else "List Number 2")
    paragraph.paragraph_format.left_indent = Mm(8 + level * 6)
    paragraph.paragraph_format.first_line_indent = Mm(-4)
    run = paragraph.add_run(plain_text(text))
    configure_run(run, 12)


def add_table(doc: Document, rows: list[list[str]], *, caption: str | None = None) -> None:
    if not rows or not rows[0]:
        return
    if caption:
        cap = doc.add_paragraph(caption, style="Caption")
        cap.paragraph_format.keep_with_next = True
        add_field(cap, f'TC "{caption}" \\f T \\l 1')
    width = len(rows[0])
    table = doc.add_table(rows=1, cols=width)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_borders(table)
    header = table.rows[0]
    set_repeat_table_header(header)
    prevent_table_row_split(header)
    for i, value in enumerate(rows[0]):
        cell = header.cells[i]
        set_cell_shading(cell, "1F4E78")
        set_cell_margins(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Mm(0)
        run = paragraph.add_run(plain_text(value))
        configure_run(run, 10, bold=True, color="FFFFFF")
    for row_index, values in enumerate(rows[1:], start=1):
        row = table.add_row()
        prevent_table_row_split(row)
        for col_index in range(width):
            value = values[col_index] if col_index < len(values) else ""
            cell = row.cells[col_index]
            if row_index % 2 == 0:
                set_cell_shading(cell, "EAF2F8")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.first_line_indent = Mm(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER
                if len(value) < 18 or re.fullmatch(r"[\d.%/ -]+", value or "")
                else WD_ALIGN_PARAGRAPH.LEFT
            )
            run = paragraph.add_run(plain_text(value))
            configure_run(run, 10)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(3)


def parse_markdown_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    index = start
    while index < len(lines) and lines[index].lstrip().startswith("|"):
        parts = [part.strip() for part in lines[index].strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", part.replace(" ", "")) for part in parts):
            rows.append(parts)
        index += 1
    return rows, index


def add_markdown_source(
    doc: Document,
    path: Path,
    chapter: int,
    table_counter: list[int],
    heading_state: HeadingNumberState,
) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    allowlist = CONCISE_SECTION_ALLOWLIST.get(path.name)
    index = 0
    paragraph_lines: list[str] = []
    in_code = False
    current_heading = path.stem.replace("-", " ")
    include_section = allowlist is None
    include_subsection = include_section

    def flush_paragraph() -> None:
        if paragraph_lines:
            add_body_paragraph(doc, " ".join(part.strip() for part in paragraph_lines))
            paragraph_lines.clear()

    while index < len(lines):
        raw = lines[index].rstrip()
        stripped = raw.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            in_code = not in_code
            index += 1
            continue
        if in_code:
            index += 1
            continue
        if not stripped:
            flush_paragraph()
            index += 1
            continue
        if index == 0 and stripped.startswith("# "):
            index += 1
            continue
        heading = re.match(r"^(#{2,4})\s+(.+)$", stripped)
        if heading:
            flush_paragraph()
            level = min(len(heading.group(1)), 4)
            title = plain_text(heading.group(2))
            title = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", title)
            title = title.replace("Stage 2 ", "").replace("Stage 3 ", "").replace("Stage 4 ", "")
            current_heading = clean_heading_title(title)
            if allowlist is not None:
                if level == 2:
                    include_section = current_heading in allowlist
                    include_subsection = include_section
                else:
                    include_subsection = include_section and current_heading in allowlist
                if not (include_section and include_subsection):
                    index += 1
                    continue
            add_numbered_heading(doc, heading_state, current_heading, level)
            index += 1
            continue
        if not (include_section and include_subsection):
            index += 1
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            rows, index = parse_markdown_table(lines, index)
            table_counter[0] += 1
            add_table(
                doc,
                rows,
                caption=f"Table {chapter}.{table_counter[0]}  {current_heading}",
            )
            continue
        bullet = re.match(r"^[-*]\s+(.+)$", stripped)
        if bullet:
            flush_paragraph()
            add_bullet(doc, bullet.group(1))
            index += 1
            continue
        numbered = re.match(r"^\d+\.\s+(.+)$", stripped)
        if numbered:
            flush_paragraph()
            add_numbered(doc, numbered.group(1))
            index += 1
            continue
        if stripped.startswith(">"):
            flush_paragraph()
            add_body_paragraph(doc, stripped.lstrip("> "), indent=False, italic=True)
            index += 1
            continue
        if re.fullmatch(r"[-=]{3,}", stripped):
            index += 1
            continue
        paragraph_lines.append(stripped)
        index += 1
    flush_paragraph()


def add_title_page(doc: Document) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(14)
    paragraph.paragraph_format.first_line_indent = Mm(0)
    paragraph.add_run().add_picture(str(LOGO), width=Mm(80))

    p = doc.add_paragraph(style="Title")
    p.add_run("Real-Time Indian Sign Language Communication Assistant")
    add_centered(doc, "A thesis submitted in partial fulfillment of the requirements for the degree of", 12)
    add_centered(doc, "Bachelor of Technology", 16, True)
    add_centered(doc, "in", 12)
    add_centered(doc, "Computer Science and Engineering", 16, True, 14)
    add_centered(doc, "by", 12)
    for name, roll in STUDENTS:
        add_centered(doc, f"{name}   ({roll})", 13, True, 4)
    add_centered(doc, "", 5, space_after=2)
    add_centered(doc, "Under the supervision of", 12)
    add_centered(doc, "Dr. Rahul Khokale", 14, True, 2)
    add_centered(doc, "Dean, School of Engineering and Technology", 12, space_after=16)
    add_centered(doc, "Department of Computer Science and Engineering", 12, True, 3)
    add_centered(doc, "School of Engineering and Technology", 12, True, 3)
    add_centered(doc, "G H Raisoni University, Saikheda", 12, True, 3)
    add_centered(doc, "November 2026", 12, True)


def add_front_page(
    doc: Document,
    heading: str,
    body: list[str],
    *,
    page_break_before: bool = True,
) -> None:
    title = doc.add_heading(heading, level=1)
    title.paragraph_format.page_break_before = page_break_before
    title.paragraph_format.space_before = Mm(25)
    for text in body:
        add_body_paragraph(doc, text)


def add_signature_table(doc: Document, labels: list[str], columns=2) -> None:
    rows = (len(labels) + columns - 1) // columns
    table = doc.add_table(rows=rows, cols=columns)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, label in enumerate(labels):
        cell = table.cell(idx // columns, idx % columns)
        set_cell_margins(cell, top=260, bottom=80)
        cell.text = "\n____________________________\n" + label
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Mm(0)
            for run in paragraph.runs:
                configure_run(run, 11)
    set_table_borders(table, color="FFFFFF", size="0")


def add_front_matter(doc: Document) -> None:
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section(section)
    section.different_first_page_header_footer = False
    set_page_number_format(section, "lowerRoman", 1)
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(p, "PAGE", "i")

    add_front_page(
        doc,
        "Certificate of Examination",
        [
            "We, the undersigned, have examined the thesis entitled Real-Time Indian Sign Language Communication Assistant submitted by Keyur Sherke, Divya Lonare, Lucky Dhepe, and Alkesh Soni in partial fulfillment of the requirements for the Bachelor of Technology degree in Computer Science and Engineering.",
            "After examining the thesis and the official project record, we approve the work for evaluation. The approval records the volume, technical correctness, documented results, and originality of the submitted project. It does not remove the candidates' responsibility for the accuracy of the data, citations, and claims made in the thesis.",
        ],
        page_break_before=False,
    )
    add_signature_table(
        doc,
        [
            "Supervisor",
            "Internal Member",
            "Project Coordinator",
            "External Examiner",
            "Dean, School of Engineering and Technology",
            "Dean Academics",
        ],
    )

    add_front_page(
        doc,
        "Declaration",
        [
            "We declare that the thesis entitled Real-Time Indian Sign Language Communication Assistant records the work carried out by us under the supervision of Dr. Rahul Khokale. The implementation, experiments, analysis, and conclusions reported here are based on the project repository, the cited research literature, and the recorded benchmark artifacts.",
            "Ideas, datasets, software libraries, figures, and published results belonging to others are acknowledged through citations and references. We have not knowingly fabricated data, concealed failed experiments, or represented the isolated-sign classifier as a complete sign-language translation system. This thesis has not been submitted previously for another degree or diploma.",
        ],
    )
    student_table = doc.add_table(rows=1, cols=2)
    student_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (name, roll) in enumerate(STUDENTS):
        if idx and idx % 2 == 0:
            student_table.add_row()
        cell = student_table.cell(idx // 2, idx % 2)
        cell.text = f"\n____________________________\n{name}\n{roll}"
        set_cell_margins(cell, top=220, bottom=80)
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Mm(0)
            for run in p.runs:
                configure_run(run, 11)
    set_table_borders(student_table, color="FFFFFF", size="0")

    add_front_page(
        doc,
        "Supervisor Certificate",
        [
            "This is to certify that the work presented in the thesis entitled Real-Time Indian Sign Language Communication Assistant was carried out by Keyur Sherke, Divya Lonare, Lucky Dhepe, and Alkesh Soni under my supervision and guidance. The work forms part of the requirements for the Bachelor of Technology degree in Computer Science and Engineering at G H Raisoni University, Saikheda.",
            "To the best of my knowledge, the thesis reports the students' project work and has not been submitted earlier, in whole or in part, for a degree or diploma at another institution.",
        ],
    )
    add_signature_table(doc, ["Dr. Rahul Khokale\nSupervisor and Dean, SOET"], columns=1)

    add_front_page(
        doc,
        "Acknowledgement",
        [
            "We thank our supervisor, Dr. Rahul Khokale, for reviewing the direction of the project and for allowing us to develop it through successive dataset, modelling, and live-inference stages. His feedback helped us separate benchmark performance from the more difficult problem of reliable webcam use.",
            "We are grateful to the faculty of the Department of Computer Science and Engineering and the School of Engineering and Technology for the facilities and academic guidance provided during the project. We also acknowledge AI4Bharat and the creators of the INCLUDE dataset, Google MediaPipe, PyTorch, OpenCV, FastAPI, and the authors of the research cited in this thesis.",
            "Finally, we thank our families and classmates for their patience during long dataset downloads, feature extraction, model training, testing, and presentation preparation.",
        ],
    )

    add_front_page(
        doc,
        "Abstract",
        [
            "This project investigates isolated Indian Sign Language recognition from ordinary RGB video. The implemented pipeline detects both hands and selected upper-body pose points with Google MediaPipe, normalizes the landmark coordinates, samples each clip to a maximum of 64 frames, and classifies the resulting sequence with a project-trained model. One temporal frame contains 255 values derived from 51 landmarks, confidence values, and detection indicators.",
            "The data work used the AI4Bharat INCLUDE dataset. The local collection contains 4,284 verified videos occupying 53.84 GB. The first benchmark used INCLUDE-50 with 958 videos and 50 classes. The complete local benchmark excluded the unavailable Second (Number) class and retained 4,284 videos across 262 classes. All selected videos were converted to validated compressed landmark archives.",
            "Three model families were compared. On the full INCLUDE test split, the radial-basis-function Support Vector Machine reached 51.05 percent Macro F1, the Long Short-Term Memory network reached 64.01 percent, and the compact Transformer reached 94.47 percent. The Transformer correctly classified 770 of 816 test videos. A larger Transformer performed worse on validation data, so the compact model was retained.",
            "Offline inference was then connected to checkpoint loading, single-video prediction, manual webcam sequence capture, unknown rejection, duplicate suppression, evaluation logs, FastAPI endpoints, and a React presentation interface. A known INCLUDE video for the sign hat produced the correct top prediction. Live webcam trials remain less reliable because the training recordings and the demonstration environment differ in signer, framing, movement timing, handedness, and landmark coverage. The present system is therefore an isolated-sign research prototype, not a continuous ISL translator. Future work must collect consented webcam data, calibrate rejection thresholds, evaluate unseen local signers, and improve robustness to occlusion and recording differences.",
        ],
    )

    add_front_page(doc, "Contents", [])
    toc = doc.add_paragraph()
    toc.paragraph_format.first_line_indent = Mm(0)
    add_field(toc, 'TOC \\o "1-3" \\h \\z \\u', "Update this field in Microsoft Word")

    add_front_page(doc, "List of Figures", [])
    lof = doc.add_paragraph()
    lof.paragraph_format.first_line_indent = Mm(0)
    add_field(lof, "TOC \\f F \\h \\z", "Update this field in Microsoft Word")

    table_list_title = doc.add_heading("List of Tables", level=1)
    table_list_title.paragraph_format.page_break_before = True
    table_list_title.paragraph_format.space_before = Mm(0)
    lot = doc.add_paragraph()
    lot.paragraph_format.first_line_indent = Mm(0)
    add_field(lot, "TOC \\f T \\h \\z", "Update this field in Microsoft Word")

    abbreviation_title = doc.add_heading("List of Abbreviations", level=1)
    abbreviation_title.paragraph_format.page_break_before = True
    abbreviation_title.paragraph_format.space_before = Mm(25)
    add_table(
        doc,
        [
            ["Abbreviation", "Meaning"],
            ["API", "Application Programming Interface"],
            ["CNN", "Convolutional Neural Network"],
            ["CUDA", "Compute Unified Device Architecture"],
            ["F1", "Harmonic mean of precision and recall"],
            ["FPS", "Frames per second"],
            ["GRU", "Gated Recurrent Unit"],
            ["ISL", "Indian Sign Language"],
            ["ISLRTC", "Indian Sign Language Research and Training Centre"],
            ["LSTM", "Long Short-Term Memory"],
            ["RBF", "Radial Basis Function"],
            ["SVM", "Support Vector Machine"],
            ["UI", "User Interface"],
        ],
    )


def add_figure(doc: Document, path: Path, caption: str, width_mm=150) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Mm(0)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(path), width=Mm(width_mm))
    cap = doc.add_paragraph(caption, style="Caption")
    add_field(cap, f'TC "{caption}" \\f F \\l 1')


def add_chapter_intro(doc: Document, chapter: int, title: str, paragraphs: list[str]) -> None:
    heading = doc.add_heading(f"Chapter {chapter}  {title}", level=1)
    heading.paragraph_format.space_before = Mm(35)
    for text in paragraphs:
        add_body_paragraph(doc, text)


def add_introduction_details(doc: Document, heading_state: HeadingNumberState) -> None:
    add_numbered_heading(doc, heading_state, "Problem and Motivation", 2)
    add_body_paragraph(
        doc,
        "Indian Sign Language uses handshape, orientation, movement, location, posture, and facial behaviour together. Most everyday software does not interpret these visual sequences, which limits direct communication when an ISL user and a non-signer do not share an interpreter. This project investigates a practical first step: recognizing one isolated sign at a time from ordinary RGB video and presenting the accepted class as text.",
    )
    add_body_paragraph(
        doc,
        "The work is motivated by the availability of the INCLUDE dataset, real-time landmark tracking through Google MediaPipe, and compact temporal classifiers that can run on consumer hardware. The project does not claim to translate continuous ISL conversation. Its purpose is to build and evaluate a reproducible isolated-sign recognition pipeline, then identify why a strong offline benchmark can still fail for a new webcam user.",
    )

    add_numbered_heading(doc, heading_state, "Aim and Objectives", 2)
    add_body_paragraph(
        doc,
        "The aim is to develop a landmark-based ISL communication assistant that recognizes a fixed isolated-sign vocabulary and exposes the result through command-line, webcam, API, and browser interfaces. The implementation objectives are:",
    )
    for item in (
        "prepare manifest-controlled INCLUDE splits and validated MediaPipe landmark archives;",
        "compare a classical SVM with recurrent and self-attention sequence models;",
        "select the final model using validation Macro F1 and evaluate the test split once;",
        "reuse the training-time normalization, label map, and temporal sampling during inference; and",
        "measure rejection behaviour and document the remaining gap between dataset and live-webcam use.",
    ):
        add_bullet(doc, item)

    add_numbered_heading(doc, heading_state, "Scope", 2)
    add_body_paragraph(
        doc,
        "The implemented system accepts a complete video clip or a manually bounded webcam sequence containing one sign. It detects both hands and selected upper-body pose landmarks, normalizes and samples the sequence, and returns ranked predictions from a fixed INCLUDE vocabulary. Supported outputs are text labels, probabilities, coverage measurements, and diagnostic reasons for rejecting an input.",
    )
    add_body_paragraph(
        doc,
        "Continuous sign segmentation, ISL grammar translation, unconstrained conversation, medical or legal interpretation, and automatic learning from users are outside the evaluated scope. The prototype is a research system and should not replace a qualified interpreter in settings where a wrong output could cause harm.",
    )

    add_numbered_heading(doc, heading_state, "Requirements and Success Criteria", 2)
    add_table(
        doc,
        [
            ["Area", "Requirement"],
            ["Data", "Use explicit manifests, stable class identifiers, and reproducible train, validation, and test splits."],
            ["Features", "Store a fixed landmark schema with masks, confidence, timestamps, and extraction metadata."],
            ["Models", "Train comparable baselines and choose hyperparameters without consulting the frozen test result."],
            ["Inference", "Load a self-describing checkpoint and apply the same sampling and normalization used in training."],
            ["Usability", "Support uploaded video and explicit start/stop webcam capture with visible rejection reasons."],
            ["Quality", "Report accuracy, Macro F1, class errors, landmark coverage, automated tests, and known limitations."],
        ],
        caption="Table 1.1  Project requirements",
    )
    add_body_paragraph(
        doc,
        "The modelling milestone is successful when the pipeline processes the selected manifests without silent omissions, produces validated features, and improves over the non-temporal SVM baseline. The application milestone requires a repeatable prediction path, automated tests, and honest rejection of inputs that do not meet minimum sequence or landmark-coverage conditions.",
    )

    add_numbered_heading(doc, heading_state, "Ethics and Accessibility", 2)
    add_body_paragraph(
        doc,
        "Any locally recorded evaluation data must be collected with informed consent, limited to the stated experiment, and stored without unnecessary personal information. Dataset and live results must be reported separately because signer, camera, clothing, background, and movement differences can change performance. Confidence values must not be presented as proof that a sign was understood correctly.",
    )
    add_body_paragraph(
        doc,
        "The interface should use readable text, keyboard-accessible controls, clear capture states, and explicit unknown output. Development should involve Deaf and ISL users before the system is described as an assistive product. The current thesis therefore reports both the strong INCLUDE benchmark and the weaker live-webcam behaviour.",
    )

    add_numbered_heading(doc, heading_state, "Research Questions", 2)
    for item in (
        "Can MediaPipe hand and pose landmarks represent enough movement information to classify the selected INCLUDE signs?",
        "How do SVM, LSTM, and compact Transformer models compare when trained on the same landmark archives and split identities?",
        "Which data and interface changes are required to transfer the offline classifier to reliable live use?",
    ):
        add_numbered(doc, item)


def add_literature_review(doc: Document, heading_state: HeadingNumberState) -> None:
    add_numbered_heading(doc, heading_state, "Research Context", 2)
    add_body_paragraph(
        doc,
        "Automatic sign-language systems are usually divided into fingerspelling, isolated-sign recognition, continuous-sign recognition, and translation. The present work belongs to isolated-sign recognition because every input clip contains one labelled sign. Continuous recognition would also need to locate sign boundaries, while translation would have to model ISL grammar and produce a natural spoken-language sentence [9].",
    )
    add_body_paragraph(
        doc,
        "Sridhar and colleagues introduced INCLUDE as a large isolated Indian Sign Language dataset and published the benchmark at ACM Multimedia 2020 [1]. Its class labels, semantic folders, and official split manifests made it suitable for a controlled comparison of landmark-based classifiers. ISLTranslate later supplied 31,000 continuous ISL-English sentence or phrase pairs [7], and iSign expanded the research setting to more than 118,000 pairs and several pose, text, and semantic tasks [8]. These resources describe longer-term translation goals, but they do not change the scope of the current isolated-sign prototype.",
    )
    add_body_paragraph(
        doc,
        "MediaPipe Hands estimates 21 landmarks for each detected hand and is designed for interactive on-device tracking [3]. This project combines those hand points with nine upper-body pose points. The resulting representation removes most background texture and clothing information before classification, reducing the amount of data needed compared with an end-to-end pixel model. It can still fail when fingers overlap, the hand leaves the frame, motion blur hides joints, or the webcam view differs from the training recordings.",
    )
    add_body_paragraph(
        doc,
        "The model comparison follows three established approaches. Support Vector Machines construct separating decision surfaces in a transformed feature space [4]. LSTM networks use recurrent memory and gates to retain information across a sequence [5]. Transformers replace recurrence with self-attention, allowing one frame to compare directly with another while retaining order through positional information [6]. The project tests these approaches on the same landmark archives and selects models by validation Macro F1.",
    )
    add_table(
        doc,
        [
            ["Source", "Contribution", "Use in this project"],
            ["INCLUDE [1]", "Isolated ISL dataset and benchmark", "Primary training and evaluation data"],
            ["MediaPipe Hands [3]", "Real-time hand landmark tracking", "Feature extraction for both hands"],
            ["Support-vector networks [4]", "Margin-based kernel classifier", "Classical sequence-summary baseline"],
            ["LSTM [5]", "Recurrent long-range memory", "Temporal baseline"],
            ["Transformer [6]", "Self-attention sequence model", "Selected classifier"],
            ["ISLTranslate [7]", "Continuous ISL-English pairs", "Future translation reference"],
            ["iSign [8]", "Pose, video, text, and semantic tasks", "Future sentence-level research reference"],
            ["ISLR survey [9]", "Taxonomy and methods for isolated recognition", "Scope and evaluation context"],
            ["ISLRTC dictionary [10]", "Authoritative vocabulary reference", "Sign and terminology verification"],
        ],
        caption="Table 2.1  Primary literature and its use in the project",
    )


def add_system_design_details(doc: Document, heading_state: HeadingNumberState) -> None:
    add_numbered_heading(doc, heading_state, "System Architecture", 2)
    add_body_paragraph(
        doc,
        "The application separates data preparation, model training, inference, and presentation. Raw videos remain outside the Git repository. Manifest loaders select the required split, the path resolver handles MOV and MP4 extension differences, and the extractor writes versioned NPZ archives. Training scripts consume only those manifest-selected archives. The final checkpoint stores the model configuration, normalization statistics, and label map needed by inference.",
    )
    add_figure(doc, SYSTEM_DIAGRAM, "Figure 3.1  End-to-end recognition pipeline", 155)
    add_body_paragraph(
        doc,
        "During inference, a webcam or uploaded video supplies frames to MediaPipe. The same landmark order and normalization rules used for training produce a 64 by 255 tensor. The compact Transformer returns one score per sign class. A decision layer can reject the result when too few frames are present, hand coverage is poor, probability is low, or the leading classes are too close. Accepted output is presented as text and can later be connected to speech synthesis.",
    )


def add_method_equations(doc: Document, heading_state: HeadingNumberState) -> None:
    add_numbered_heading(doc, heading_state, "Evaluation Equations", 2)
    add_body_paragraph(
        doc,
        "For one sign class, true positives are correctly recognized samples, false positives are other signs incorrectly assigned to the class, and false negatives are samples of the class assigned elsewhere. The project calculates the following measures for every class.",
    )
    for equation in (
        "Precision = TP / (TP + FP)                                      (4.1)",
        "Recall = TP / (TP + FN)                                         (4.2)",
        "F1 = 2 x Precision x Recall / (Precision + Recall)              (4.3)",
        "Macro F1 = mean of the F1 scores for all classes                (4.4)",
    ):
        add_centered(doc, equation, 11, False, 10)
    add_body_paragraph(
        doc,
        "Macro F1 is the primary selection measure because every class receives equal weight. Accuracy remains useful as the fraction of correctly classified videos, but it can hide poor behavior on less frequent classes.",
    )


def add_implementation_details(doc: Document, heading_state: HeadingNumberState) -> None:
    add_numbered_heading(doc, heading_state, "Checkpoint and Prediction Path", 2)
    add_body_paragraph(
        doc,
        "The TemporalPredictor loads a trusted PyTorch checkpoint, checks that every required metadata field is present, reconstructs the recorded architecture, and restores the trained state dictionary. It also validates the normalization arrays and requires contiguous class identifiers. Real frames are standardized with the stored training mean and standard deviation, while padded frames remain zero. Inference runs under torch.inference_mode and returns ranked labels with softmax probabilities.",
    )
    add_numbered_heading(doc, heading_state, "Manual Isolated Webcam Capture", 2)
    add_body_paragraph(
        doc,
        "A continuously sliding window initially produced unstable output because the model had learned from complete isolated clips. The webcam script therefore uses an explicit start and stop interaction. Space starts a capture, the user performs one sign, and Space stops the capture and requests one prediction. Short captures are padded and longer captures are sampled uniformly. This interaction matches the training task more closely and makes failures easier to log.",
    )
    add_figure(
        doc,
        WEBCAM_WORKFLOW,
        "Figure 6.1  Webcam sign-boundary trial and manual capture workflow",
        155,
    )
    add_numbered_heading(doc, heading_state, "Unknown Rejection and Output Control", 2)
    add_body_paragraph(
        doc,
        "The rejection policy checks the number of frames, hand coverage, pose-normalization coverage, top probability, and the margin between the first two predictions. The default policy requires at least 16 captured frames in manual mode, 50 percent hand coverage, 80 percent normalization coverage, probability of at least 0.75, and a margin of at least 0.20. These values are implementation defaults and still require calibration with separate live-development recordings.",
    )
    add_numbered_heading(doc, heading_state, "FastAPI and React Interface", 2)
    add_body_paragraph(
        doc,
        "The FastAPI service exposes health, benchmark, reference-video, uploaded-video prediction, and browser-landmark prediction routes. The inference service loads the final checkpoint lazily and protects prediction with a lock. The React interface can display the camera, detected landmarks, model status, ranked results, benchmark values, reference clips, and a short system explanation for demonstrations. Browser landmarks can be sent to the backend as a complete isolated sequence.",
    )
    add_table(
        doc,
        [
            ["Component", "Status", "Purpose"],
            ["Checkpoint loader", "Implemented", "Reconstructs the trained architecture and label metadata."],
            ["Video predictor", "Implemented", "Runs MediaPipe extraction and ranked sequence prediction."],
            ["Manual webcam capture", "Implemented", "Records one bounded isolated gesture."],
            ["Unknown rejection", "Implemented; calibration pending", "Rejects short or low-quality sequences and weak decisions."],
            ["FastAPI service", "Implemented", "Provides health, benchmark, video, and landmark routes."],
            ["React interface", "Implemented", "Shows capture state, landmarks, predictions, and benchmark evidence."],
            ["Live-user study", "Pending", "Must measure unseen users, false emissions, and end-to-end latency."],
        ],
        caption="Table 6.1  Application implementation status",
    )
    add_numbered_heading(doc, heading_state, "Automated Verification", 2)
    add_body_paragraph(
        doc,
        "The current test suite covers manifests, nested Extra paths, feature schemas, extraction metadata, MediaPipe hand assignment, temporal sampling, normalization, quality reports, model output shapes, Transformer padding invariance, checkpoint loading, ranked prediction, live buffers, rejection, stabilization, evaluation logs, and API behavior. A complete run on 28 October 2026 passed all 74 tests in 5.45 seconds when the optional test-client dependency and a writable temporary directory were supplied.",
    )


def add_conclusion(doc: Document) -> None:
    add_chapter_intro(
        doc,
        7,
        "Conclusions and Future Work",
        [
            "The project produced a reproducible landmark-based isolated Indian Sign Language classifier and connected it to offline and live inference components. The strongest result came from a compact Transformer operating on MediaPipe hand and pose sequences. It reached 94.47 percent Macro F1 on the 262-class full-INCLUDE test split, compared with 64.01 percent for LSTM and 51.05 percent for the RBF SVM.",
            "The benchmark result answers the research question for the INCLUDE environment: the extracted landmark sequences contain enough spatial and temporal information to distinguish a large isolated-sign vocabulary. It does not establish reliable recognition for arbitrary webcam users. The demonstration gap appeared when a known INCLUDE video was predicted correctly but newly recorded gestures were often rejected or assigned the wrong class.",
        ],
    )
    heading_state = HeadingNumberState(7)
    add_numbered_heading(doc, heading_state, "Conclusions", 2)
    conclusions = [
        "Manifest-driven processing prevented pilot files and missing videos from entering the benchmark silently.",
        "A fixed 51-landmark schema with masks, confidence, timestamps, and normalization was reusable across SVM, recurrent models, and Transformers.",
        "The compact Transformer produced the strongest full benchmark; increasing model size did not improve validation Macro F1.",
        "Checkpoint metadata, explicit capture boundaries, and automated tests made inference reproducible, but live performance remains limited by domain shift and landmark failures.",
    ]
    for item in conclusions:
        add_bullet(doc, item)

    add_numbered_heading(doc, heading_state, "Current Limitations", 2)
    add_body_paragraph(
        doc,
        "The official INCLUDE split has not been proven signer-disjoint in this project. The recordings come from a controlled source environment and may contain signer, background, or capture patterns that are easier to learn than a new webcam setting. MediaPipe omits facial detail in the selected schema, and overlapping hands can reduce detection coverage. The model recognizes one sign from a fixed vocabulary and does not segment continuous signing or translate ISL grammar.",
    )
    add_body_paragraph(
        doc,
        "The rejection thresholds are reasonable defaults rather than final operating points. A high threshold can reject correct signs, while a low threshold can emit confident but incorrect labels. Live evaluation must therefore report both recognition accuracy and false emissions on unknown motions. The current presentation interface demonstrates the components but is not yet a validated assistive product.",
    )

    add_numbered_heading(doc, heading_state, "Future Work", 2)
    future = [
        "Record a consented local dataset with several signers, repeated sessions, varied lighting, and the same camera position used by the application.",
        "Keep every local signer in only one of the train, validation, or test groups and publish the split manifest with the thesis artifacts.",
        "Calibrate probability, margin, hand-coverage, and neutral-state thresholds on live-development recordings without reopening the frozen INCLUDE test split.",
        "Evaluate a hybrid model only if landmark improvements are insufficient. A lightweight visual encoder could supply hand-crop appearance features for contacts and occlusions that MediaPipe misses.",
        "Measure end-to-end latency and add user correction, text-to-speech, vocabulary guidance, privacy controls, and accessible status messages before deployment.",
    ]
    for item in future:
        add_numbered(doc, item)


def add_student_profile_card(doc: Document, name: str, student_id: str) -> None:
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    row = table.rows[0]
    row.height = Mm(84)
    row.height_rule = WD_ROW_HEIGHT_RULE.EXACTLY
    photo_cell, details_cell = row.cells
    photo_cell.width = Mm(60)
    details_cell.width = Mm(100)
    set_cell_margins(photo_cell, top=240, start=180, bottom=240, end=180)
    set_cell_margins(details_cell, top=300, start=300, bottom=300, end=300)
    photo_cell.text = "Paste passport-size\nphoto here"
    for paragraph in photo_cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Mm(0)
        paragraph.paragraph_format.line_spacing = 1.0
        for run in paragraph.runs:
            configure_run(run, 11.5, italic=True)

    details_cell.text = ""
    details = [
        ("Name", name),
        ("Student ID", student_id),
        ("Father's name", "____________________________"),
        ("Mother's name", "____________________________"),
        ("Date of birth", "____________________________"),
        ("Email", "____________________________"),
        ("Permanent address", "\n____________________________"),
    ]
    for index, (label, value) in enumerate(details):
        paragraph = details_cell.paragraphs[0] if index == 0 else details_cell.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.first_line_indent = Mm(0)
        paragraph.paragraph_format.line_spacing = 1.15
        paragraph.paragraph_format.space_after = Pt(5)
        label_run = paragraph.add_run(f"{label}: ")
        configure_run(label_run, 11.5, bold=True)
        value_run = paragraph.add_run(value)
        configure_run(value_run, 11.5)
    set_table_borders(table, color="707070", size="10")
    for cell in table.rows[0].cells:
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(12)


def add_student_profiles(doc: Document) -> None:
    doc.add_heading("Appendix IV  Student Profiles", level=1)
    for name, student_id in STUDENTS[:2]:
        add_student_profile_card(doc, name, student_id)

    doc.add_page_break()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.first_line_indent = Mm(0)
    title.paragraph_format.space_after = Pt(14)
    run = title.add_run("Appendix IV  Student Profiles Continued")
    configure_run(run, 15, bold=True)
    for name, student_id in STUDENTS[2:]:
        add_student_profile_card(doc, name, student_id)


def add_appendices_and_references(doc: Document) -> None:
    doc.add_heading("Appendix I  Reproducibility Commands", level=1)
    add_body_paragraph(
        doc,
        "The following commands describe the main repeatable project operations. Dataset extraction and training commands are intentionally shown for documentation and should be run only after checking paths, storage space, and device availability.",
    )
    commands = [
        "uv run python scripts/report_landmark_dataset_quality.py --config configs/landmarks_include.toml",
        "uv run python scripts/train_svm_baseline.py --config configs/landmarks_include.toml --evaluate-test",
        "uv run python scripts/train_temporal_baselines.py --config configs/landmarks_include.toml --models lstm --device cuda --evaluate-test",
        "uv run python scripts/train_temporal_baselines.py --config configs/landmarks_include.toml --models transformer --device cuda --evaluate-test",
        "uv run python scripts/predict_landmark_video.py --video <video> --checkpoint <selected_final.pt> --device cuda",
        "uv run python scripts/run_webcam_inference.py --checkpoint <selected_final.pt> --device cuda --mirror",
        "uv run pytest -q",
    ]
    for command in commands:
        p = doc.add_paragraph(style="Code")
        p.paragraph_format.first_line_indent = Mm(0)
        run = p.add_run(command)
        configure_run(run, 9)

    doc.add_heading("Appendix II  Feature Schema", level=1)
    add_table(
        doc,
        [
            ["Feature group", "Count per frame", "Description"],
            ["Left hand coordinates", "63", "21 landmarks x 3 coordinates"],
            ["Right hand coordinates", "63", "21 landmarks x 3 coordinates"],
            ["Pose coordinates", "27", "9 landmarks x 3 coordinates"],
            ["Confidence", "51", "One confidence value per landmark"],
            ["Detected mask", "51", "One presence indicator per landmark"],
            ["Total", "255", "Model values per temporal frame"],
        ],
        caption="Table A.1  Temporal feature schema",
    )
    add_body_paragraph(
        doc,
        "Every sample is represented by at most 64 real frames. Short sequences are padded on the right, and the valid-timestep mask identifies the real prefix. Transformer attention masks prevent padding from affecting the classification token.",
    )

    doc.add_heading("Appendix III  Final Benchmark Summary", level=1)
    add_table(
        doc,
        [
            ["Benchmark", "Model", "Test accuracy", "Test Macro F1"],
            ["INCLUDE-50", "RBF SVM", "67.19%", "63.94%"],
            ["INCLUDE-50", "LSTM", "71.35%", "63.16%"],
            ["INCLUDE-50", "Compact Transformer", "97.92%", "97.83%"],
            ["Full INCLUDE", "RBF SVM", "53.92%", "51.05%"],
            ["Full INCLUDE", "LSTM", "64.83%", "64.01%"],
            ["Full INCLUDE", "Compact Transformer", "94.36%", "94.47%"],
        ],
        caption="Table A.2  Locked test results",
    )

    add_student_profiles(doc)

    doc.add_heading("References", level=1)
    refs = [
        "[1] Sridhar, G., Gopalakrishnan, R. K., and others, 'INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition,' Proceedings of the 28th ACM International Conference on Multimedia, 2020, doi:10.1145/3394171.3413528.",
        "[2] Lugaresi, C., Tang, J., Nash, H., and others, 'MediaPipe: A Framework for Building Perception Pipelines,' arXiv:1906.08172, 2019.",
        "[3] Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C. L., and Grundmann, M., 'MediaPipe Hands: On-device Real-time Hand Tracking,' arXiv:2006.10214, 2020.",
        "[4] Cortes, C. and Vapnik, V., 'Support-vector Networks,' Machine Learning, vol. 20, pp. 273-297, 1995, doi:10.1007/BF00994018.",
        "[5] Hochreiter, S. and Schmidhuber, J., 'Long Short-Term Memory,' Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997, doi:10.1162/neco.1997.9.8.1735.",
        "[6] Vaswani, A., Shazeer, N., Parmar, N., and others, 'Attention Is All You Need,' Advances in Neural Information Processing Systems 30, 2017, arXiv:1706.03762.",
        "[7] Joshi, A., Agrawal, S., and Modi, A., 'ISLTranslate: Dataset for Translating Indian Sign Language,' Findings of the Association for Computational Linguistics: ACL 2023, 2023, arXiv:2307.05440.",
        "[8] Joshi, A., Mohanty, R., Kanakanti, M., Mangla, A., Choudhary, S., Barbate, M., and Modi, A., 'iSign: A Benchmark for Indian Sign Language Processing,' Findings of ACL 2024, pp. 10827-10844, 2024, doi:10.18653/v1/2024.findings-acl.643.",
        "[9] Sarhan, N., Frintrop, S., and others, 'Unraveling a Decade: A Comprehensive Survey on Isolated Sign Language Recognition,' Proceedings of the ICCV Workshops, 2023.",
        "[10] Indian Sign Language Research and Training Centre, 'ISL Dictionary and Frequently Asked Questions,' https://islrtc.nic.in/faq/, accessed 28 October 2026.",
        "[11] AI4Bharat, 'INCLUDE Dataset Repository and Official Split Manifests,' https://github.com/AI4Bharat/INCLUDE, accessed 28 October 2026.",
        "[12] AI4Bharat, 'INCLUDE: Indian Lexicon Sign Language Dataset, Zenodo Version 1,' https://zenodo.org/records/4010759, accessed 28 October 2026.",
    ]
    for ref in refs:
        paragraph = doc.add_paragraph(style="Normal")
        paragraph.paragraph_format.first_line_indent = Mm(-8)
        paragraph.paragraph_format.left_indent = Mm(8)
        paragraph.paragraph_format.line_spacing = 1.15
        run = paragraph.add_run(ref)
        configure_run(run, 11)


def set_update_fields(doc: Document) -> None:
    settings = doc.settings._element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        update = OxmlElement("w:updateFields")
        settings.append(update)
    update.set(qn("w:val"), "true")


def add_main_text(doc: Document) -> None:
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section(section)
    section.different_first_page_header_footer = True
    set_page_number_format(section, "decimal", 1)
    section.footer.is_linked_to_previous = False
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(footer_p, "PAGE", "2")
    section.first_page_footer.is_linked_to_previous = False
    section.first_page_footer.paragraphs[0].clear()

    intros = {
        1: (
            "Introduction",
            [
                "Indian Sign Language communicates through coordinated handshape, orientation, location, movement, body posture, and facial behavior. A recognition system must therefore examine an ordered visual sequence rather than treat every sign as a static hand pose.",
                "This project studies whether an ordinary webcam, MediaPipe landmarks, and a compact sequence classifier can recognize one sign at a time from a fixed ISL vocabulary. The system converts an accepted prediction to text. Continuous conversation, grammatical translation, and high-risk interpretation remain outside the present scope.",
            ],
        ),
        2: (
            "Literature Review",
            [
                "The literature review connects the project's isolated-sign task with published ISL datasets, landmark tracking, and sequence-classification methods. It also explains why resources intended for continuous translation were studied but not mixed into the training benchmark.",
            ],
        ),
        3: (
            "Dataset and System Design",
            [
                "The system design begins with a versioned dataset manifest and ends with a checkpoint that can reproduce the training-time feature path during inference. This chapter records the local data inventory, path rules, landmark schema, normalization, archive contract, and application architecture.",
            ],
        ),
        4: (
            "Methodology and Model Development",
            [
                "The experimental method was developed in stages: a 21-video extraction pilot, a complete INCLUDE-50 benchmark, full-INCLUDE feature reuse and extraction, classical and neural model training, and validation-based model selection. The same landmark archives and split identities were used across the compared classifiers.",
            ],
        ),
        5: (
            "Results and Discussion",
            [
                "Results are reported separately for INCLUDE-50 and the locally complete 262-class INCLUDE benchmark. Test values are treated as frozen results. Architecture and epoch choices were made from validation Macro F1 before final test evaluation.",
            ],
        ),
        6: (
            "Application Implementation and Testing",
            [
                "After model selection, the project moved from offline evaluation to a usable prediction path. The implementation includes checkpoint reconstruction, in-memory video prediction, isolated webcam capture, output rejection, evaluation logs, API routes, and a browser interface.",
            ],
        ),
    }

    for chapter in range(1, 7):
        title, paragraphs = intros[chapter]
        add_chapter_intro(doc, chapter, title, paragraphs)
        heading_state = HeadingNumberState(chapter)
        if chapter == 1:
            add_introduction_details(doc, heading_state)
        if chapter == 2:
            add_literature_review(doc, heading_state)
        if chapter == 3:
            add_system_design_details(doc, heading_state)
        if chapter == 4:
            add_method_equations(doc, heading_state)
        table_counter = [1 if chapter in {2, 3} else 0]
        for path in CHAPTER_SOURCES[chapter]:
            add_markdown_source(doc, path, chapter, table_counter, heading_state)
        if chapter == 6:
            add_implementation_details(doc, heading_state)

    add_conclusion(doc)
    add_appendices_and_references(doc)


def main() -> None:
    if not TEMPLATE.exists():
        raise FileNotFoundError(TEMPLATE)
    if not LOGO.exists():
        raise FileNotFoundError(LOGO)
    if not SYSTEM_DIAGRAM.exists():
        raise FileNotFoundError(SYSTEM_DIAGRAM)
    if not WEBCAM_WORKFLOW.exists():
        raise FileNotFoundError(WEBCAM_WORKFLOW)

    WORK.mkdir(parents=True, exist_ok=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    working = WORK / "thesis-working.docx"
    shutil.copy2(TEMPLATE, working)
    doc = Document(working)
    clear_document_body(doc)
    configure_styles(doc)
    configure_section(doc.sections[0])
    doc.sections[0].different_first_page_header_footer = True
    for section in doc.sections:
        section.header.is_linked_to_previous = False
        section.footer.is_linked_to_previous = False
        for paragraph in section.header.paragraphs:
            paragraph.clear()
        for paragraph in section.footer.paragraphs:
            paragraph.clear()

    add_title_page(doc)
    add_front_matter(doc)
    add_main_text(doc)
    set_update_fields(doc)

    core = doc.core_properties
    core.title = "Real-Time Indian Sign Language Communication Assistant"
    core.subject = "Bachelor of Technology thesis in Computer Science and Engineering"
    core.author = ", ".join(name for name, _ in STUDENTS)
    core.keywords = "Indian Sign Language, MediaPipe, Transformer, isolated sign recognition"
    core.comments = "Final-year project thesis"

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
