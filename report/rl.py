"""ReportLab helpers that reproduce the look of the Lab 2 report
(Times, centered title block, numbered sections, grey-header tables,
Courier command blocks, centered grey figure captions)."""
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=11, leading=14.5, spaceAfter=7, alignment=TA_LEFT)
TITLE = ParagraphStyle("title", fontName="Times-Bold", fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=4)
SUB = ParagraphStyle("sub", fontName="Times-Roman", fontSize=11, leading=14, alignment=TA_CENTER)
H1 = ParagraphStyle("h1", fontName="Times-Bold", fontSize=14, leading=18, spaceBefore=10, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="Times-Bold", fontSize=11.5, leading=15, spaceBefore=6, spaceAfter=4, keepWithNext=1)
CAP = ParagraphStyle("cap", fontName="Times-Roman", fontSize=9.5, leading=12, alignment=TA_CENTER,
                     textColor=colors.HexColor("#555555"), spaceBefore=3, spaceAfter=10)
CELL = ParagraphStyle("cell", fontName="Times-Roman", fontSize=10, leading=12.5)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Times-Bold")
CODE = ParagraphStyle("code", fontName="Courier", fontSize=9.2, leading=11.5, leftIndent=24, spaceAfter=8)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, firstLineIndent=0, spaceAfter=4)


def P(text, style=BODY):
    return Paragraph(text, style)


def bullet(text):
    return Paragraph("&bull; " + text, BUL)


def code(text):
    return Preformatted(text, CODE)


def table(rows, widths, caption=None, align_right=(), keep=True):
    data = [[Paragraph(str(c), CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], hAlign="CENTER", repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9a9a9a")),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e6e6")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    t.setStyle(TableStyle(st))
    items = [t]
    if caption:
        items.append(P(caption, CAP))
    else:
        items.append(Spacer(1, 8))
    return KeepTogether(items) if keep else items


def figure(path, caption, width=5.7):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    img = Image(path, width=width * inch, height=width * inch * h / w)
    return KeepTogether([img, P(caption, CAP)])


def build(path, story, author):
    doc = SimpleDocTemplate(path, pagesize=letter, leftMargin=1.05 * inch, rightMargin=1.05 * inch,
                            topMargin=0.9 * inch, bottomMargin=0.9 * inch, author=author,
                            title="Lab 3: Jacobi Solver in CUDA")
    flat = []
    for f in story:
        flat.extend(f if isinstance(f, list) else [f])
    doc.build(flat)


def boxed(flowables, width=6.2):
    """a framed box around a list of flowables (the model's formula box)"""
    t = Table([[flowables]], colWidths=[width * inch], hAlign="CENTER")
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.9, colors.black),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t
