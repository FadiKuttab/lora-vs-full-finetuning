"""Typeset the English paper and render its plots from the recorded measurements."""
import csv
import re
import shutil
import subprocess
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
FIG = ROOT / "results/figures"
SOURCE = ROOT / "paper/report.md"
WIDTH, HEIGHT = A4
LEFT = 64
TEXT = WIDTH - 2 * LEFT
LABELS = ["Head only", "LoRA 4", "LoRA 8", "LoRA 16", "Full"]
INK = "#191919"
PALETTE = ["#777777", "#668DA2", "#2B627C", "#193546", "#94452E"]


def serif_fonts():
    """Embed Times New Roman where available and fall back to standard PDF fonts."""
    folder = Path("/System/Library/Fonts/Supplemental")
    paths = [folder / f"Times New Roman{suffix}.ttf"
             for suffix in ("", " Bold", " Italic", " Bold Italic")]
    if not all(path.exists() for path in paths):
        return "Times-Roman", "Times-Bold", "Times-BoldItalic"
    for name, path in zip(("TNR", "TNRB", "TNRI", "TNRBI"), paths):
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNRB",
                                  italic="TNRI", boldItalic="TNRBI")
    return "TNR", "TNRB", "TNRBI"


ROMAN, BOLD, SUBHEAD = serif_fonts()


def load(table):
    with (ROOT / "results" / table).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def measure(c, x, y, value, right=False):
    c.setFillColor(colors.HexColor(INK))
    c.setFont("Helvetica", 9.5)
    draw = c.drawRightString if right else c.drawString
    draw(x, y, value)


def bars(c, rows, accuracy=False):
    panels = [(86, "training_time_seconds", "Training time (s)", 150),
              (310, "peak_gpu_memory_MiB", "Peak allocated memory (MiB)", 1500)]
    if accuracy:
        panels = [(86, "test_accuracy", "Test accuracy (%)", 1)]
    for x, key, title, maximum in panels:
        measure(c, x, 139, title)
        length = 357 if accuracy else 133
        for index, row in enumerate(rows):
            y = 115 - 24 * index
            if x == 86:
                measure(c, 9, y, LABELS[index])
            v = float(row[key])
            c.setFillColor(colors.HexColor(PALETTE[index]))
            c.rect(x, y-1, length*v/maximum, 9, stroke=0, fill=1)
            label = f"{v:.2%}" if accuracy else f"{v:,.1f}"
            measure(c, x+length+47, y, label, True)


def draw_series(c, index, points):
    c.setStrokeColor(colors.HexColor(PALETTE[index]))
    c.setLineWidth(1.6)
    c.setDash([[], [2, 2], [6, 2], [], [7, 2, 2, 2]][index])
    c.lines([(*a, *b) for a, b in zip(points, points[1:])])
    c.setDash([])
    c.setFillColor(colors.HexColor(PALETTE[index]))
    for x, y in points:
        c.circle(x, y, 2, fill=1, stroke=0)


def learning(c, rows):
    history = load("epochs.csv")
    for i, label in enumerate(LABELS):
        x = i * 100 + 12
        draw_series(c, i, [(x, 171), (x+20, 171)])
        measure(c, x+26, 168, label)
    for x, key, title, limit in [(35, "training_loss", "Training loss", 4),
                                  (294, "validation_f1", "Validation macro F1 (%)", 100)]:
        measure(c, x, 142, title)
        for k in range(5):
            y = 30 + 24*k
            c.setLineWidth(.5)
            c.setStrokeColor(colors.lightgrey)
            c.line(x, y, x+192, y)
            measure(c, x-6, y-3, str(k*limit//4), True)
        for t in range(3):
            measure(c, x-15+t*96, 11, f"Epoch {t+1}")
        for i, row in enumerate(rows):
            values = [float(e[key]) for e in history if e["method"] == row["method"]]
            points = [(x+96*t, 30+96*v/(1 if limit == 100 else limit))
                      for t, v in enumerate(values)]
            draw_series(c, i, points)


def figures():
    rows = load("summary.csv")
    for name, height in [("learning", 185), ("resources", 155), ("accuracy", 155)]:
        path = FIG / f"{name}.pdf"
        c = Canvas(str(path), pagesize=(504, height), invariant=True)
        c.setTitle(f"Banking77 {name}")
        if name == "learning":
            learning(c, rows)
        else:
            bars(c, rows, name == "accuracy")
        c.save()
        if shutil.which("pdftoppm"):
            subprocess.run(["pdftoppm", "-singlefile", "-r", "240", "-png",
                            str(path), str(path.with_suffix(""))], check=True)


def typeset_table(c, text, top):
    rows = [[s.strip() for s in row.strip("|").split("|")]
            for row in text.splitlines() if not row.startswith("|---")]
    widths = ([114, 118, 66, 82, TEXT-380] if len(rows[0]) == 5
              else [120, 80, 128, TEXT-328])
    table = Table(rows, colWidths=widths, rowHeights=19)
    table.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), ROMAN, 11),
        ("FONT", (0, 0), (-1, 0), BOLD, 10.6),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("LINEABOVE", (0, 0), (-1, 0), .8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), .4, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), .8, colors.black),
    ]))
    _, height = table.wrap(TEXT, top)
    table.drawOn(c, LEFT, top-height)
    return top-height-13


def paragraph(c, text, top, size, leading, gap):
    font, align, indent, after = ROMAN, TA_JUSTIFY, 0, gap
    if text.startswith("# "):
        text = text[2:].replace(" banking intent", "<br/>banking intent")
        font, size, leading, align, after = BOLD, 22, 26, TA_CENTER, 18
    elif text.startswith("## "):
        text = text[3:]
        font, size, leading, align = BOLD, 15.5, 19, TA_LEFT
        top -= 6
    elif text.startswith("### "):
        text = text[4:]
        font, size, leading, align, after = SUBHEAD, 12.5, 16, TA_LEFT, 5
    elif text.startswith(("[Project code]", "[https://github.com/")):
        text = re.sub(r'\[([^\]]+)\]\((https[^)]+)\)',
                      r'<link href="\2" color="#234f6a"><u>\1</u></link>', text)
        size, leading = 10.8, 14
        align = TA_CENTER if "Project code" in text else TA_LEFT
    elif text.startswith("$$"):
        text = "<i>" + text.strip("$").replace(r"\alpha", "α" if ROMAN == "TNR" else "alpha") + "</i>"
        align, size, leading = TA_CENTER, 14, 21
    elif text.startswith(("Table ", "Figure ")):
        text = re.sub(r"^((?:Figure|Table) [0-9]+\.)", r"<b>\1</b>", text)
        size, leading, align = 10.3, 12.7, TA_LEFT
        after = 6 if text.startswith("<b>Table") else 12
    elif re.match(r"^\[\d\]", text):
        text = re.sub(r'\[([^\]]+)\]\((https[^)]+)\)', r'<link href="\2"><i>\1</i></link>', text)
        size, leading, indent, align, after = 10.5, 13.2, 15, TA_LEFT, 5
    style = ParagraphStyle("paper", fontName=font, fontSize=size, leading=leading,
                           alignment=align, leftIndent=indent, firstLineIndent=-indent)
    block = Paragraph(text, style)
    _, height = block.wrap(TEXT, top)
    block.drawOn(c, LEFT, top-height)
    return top-height-after


def render():
    pages = SOURCE.read_text(encoding="utf-8").split("<!-- page -->")
    OUT.mkdir(exist_ok=True, parents=True)
    c = Canvas(str(OUT / "banking77-lora.pdf"), pagesize=A4, invariant=True)
    c.setTitle(pages[0].splitlines()[0][2:])
    c.setAuthor("")
    for index, page in enumerate(pages, 1):
        title = page.strip().splitlines()[0].lstrip("# ")
        c.bookmarkPage(str(index))
        c.addOutlineEntry(title, str(index))
        y = HEIGHT - 55
        for text in page.strip().split("\n\n"):
            if text.startswith("|"):
                y = typeset_table(c, text, y)
                continue
            if text.startswith("!["):
                caption, filename = text[2:-1].split("](")
                height = 164 if "class_" in filename else 167 if "learning" in filename else 140
                c.drawImage(str(SOURCE.parent / filename), LEFT, y-height, TEXT, height,
                            preserveAspectRatio=True, anchor="c")
                y -= height+5
                text = caption
            y = paragraph(c, text, y, 12, 17.4, 9)
        if y < 46:
            raise ValueError(f"Page {index} overflows the text area")
        print(f"Page {index}: {y:.0f} pt remaining")
        c.setFont(ROMAN, 10)
        c.drawCentredString(WIDTH/2, 30, str(index))
        c.showPage()
    c.save()


if __name__ == "__main__":
    figures()
    render()
