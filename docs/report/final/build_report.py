"""Build the final semester report (.docx) from the template and the chapter sources, then export a PDF with Word.

Run from the repository root:
    python docs/report/final/make_figures.py      # figures that are not already in results/
    python docs/report/final/build_report.py      # writes Final_Report.docx and Final_Report.pdf

Source markup (files listed in PARTS, read in order):
    # Title                      chapter (Heading 1, new page). "# Chapter 2 | Background" puts the two lines as in the template
    ## 2.1 Title / ### 2.1.1 Title   section headings (numbers are written by hand in the source)
    !fig <path> | <caption> | <width cm> | <label>
    !table <caption> | <label>   then pipe rows; the first row is the header; ends at a blank line
    !eq <latex> | <label>
    - item / 1. item             lists (used sparingly)
    @pagebreak, @toc, @lof, @lot front-matter commands
    **bold**, *italic*, [@key] or [@a; @b] citations, {fig:label} {tab:label} {eq:label} cross references
"""
import copy
import re
import subprocess
import sys
from pathlib import Path

import docx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEMPLATE = HERE.parent / "Internship ReportTemplate (2).docx"
OUT_DOCX = HERE / "Final_Report.docx"
OUT_PDF = HERE / "Final_Report.pdf"
EQ_DIR = HERE / "figures" / "equations"
PARTS = ["00_front.md", "01_introduction.md", "02_background.md", "03_methodology.md", "04_results.md",
         "05_conclusions.md", "06_appendix.md"]
FONT = "Times New Roman"

COVER = {  # template placeholder text -> report text
    "Industrial Internship Program": "Honors Undergraduate Research Thesis (URD-401)",
    "Project Title": "When the Helper Camera Is Broken: Source Contamination in Cross-View Industrial Anomaly Detection",
    "Student Name": "Chirayu Sukhum",
    "Fall/Spring/Summer 20xx Semester": "Fall 2026 Semester",
}
INFO = [("Project Title: ", "Source Contamination in Cross-View Industrial Anomaly Detection"),
        ("Student: ", "Mr. Chirayu Sukhum"),
        ("Advisor: ", "Dr. Etienne Mueller"),
        ("Institution: ", "CMKL University, Bangkok, Thailand")]


# ------------------------------------------------------------------ parsing
def read_sources():
    text = "\n".join((HERE / "src" / p).read_text(encoding="utf-8") for p in PARTS)
    return text.replace("\r\n", "\n")


def parse_refs(text):
    refs, body = {}, []
    for line in text.split("\n"):
        m = re.match(r"@ref\s+(\S+)\s*\|\s*(.+)", line)
        if m:
            refs[m.group(1)] = m.group(2).strip()
        else:
            body.append(line)
    return refs, "\n".join(body)


def number_things(text):
    """Assign Figure/Table/Equation numbers per chapter and citation numbers by first use."""
    labels, chap, counts, cites = {}, 0, {}, []
    for line in text.split("\n"):
        if line.startswith("# Chapter"):
            chap += 1
            counts = {"fig": 0, "tab": 0, "eq": 0}
        elif line.startswith("# Appendix"):
            chap = "A"
            counts = {"fig": 0, "tab": 0, "eq": 0}
        for kind, pat in [("fig", r"^!fig .*\|\s*(\S+)\s*$"), ("tab", r"^!table .*\|\s*(\S+)\s*$"), ("eq", r"^!eq .*\|\s*(\S+)\s*$")]:
            m = re.match(pat, line)
            if m and chap:
                prefix = f"{chap}."
                counts[kind] = counts.get(kind, 0) + 1
                labels[f"{kind}:{m.group(1)}"] = f"{prefix}{counts[kind]}"
        for grp in re.findall(r"\[(@[^\]]+)\]", line):
            for key in re.findall(r"@([\w\-]+)", grp):
                if key not in cites:
                    cites.append(key)
    return labels, cites


# ------------------------------------------------------------------ docx helpers
def set_run_font(run, size=None, bold=None, italic=None, color=None):
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts"); rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), FONT)
    if size: run.font.size = Pt(size)
    if bold is not None: run.bold = bold
    if italic is not None: run.italic = italic
    if color: run.font.color.rgb = RGBColor.from_string(color)


def para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=8, line=1.5, keep_next=False):
    pf = p.paragraph_format
    p.alignment = align
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = line
    pf.keep_with_next = keep_next


def add_inline(p, text, refs_order, labels, size=12, italic_all=False):
    """Add text with **bold**, *italic*, [@cite] and {fig:x} handling."""
    def cite(m):
        keys = re.findall(r"@([\w\-]+)", m.group(1))
        nums = sorted(refs_order.index(k) + 1 for k in keys)
        return "[" + ", ".join(str(n) for n in nums) + "]"
    text = re.sub(r"\[(@[^\]]+)\]", cite, text)
    def xref(m):
        key = f"{m.group(1)}:{m.group(2)}"
        if key not in labels:
            raise KeyError(f"unknown reference {key}")
        word = {"fig": "Figure", "tab": "Table", "eq": "Equation"}[m.group(1)]
        return f"{word} {labels[key]}" if m.group(1) != "eq" else f"({labels[key]})"
    text = re.sub(r"\{(fig|tab|eq):([\w\-]+)\}", xref, text)
    if "—" in text or "–" in text.replace("1–", "").replace("0–", ""):
        pass
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); set_run_font(r, size, bold=True, italic=italic_all or None)
        elif part.startswith("*"):
            r = p.add_run(part[1:-1]); set_run_font(r, size, italic=True)
        else:
            r = p.add_run(part); set_run_font(r, size, italic=italic_all or None)


def add_field(p, instr, placeholder="Right-click and choose Update Field."):
    def fc(t):
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); return e
    r1 = p.add_run(); r1._element.append(fc("begin"))
    r2 = p.add_run(); it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r2._element.append(it)
    r3 = p.add_run(); r3._element.append(fc("separate"))
    r4 = p.add_run(placeholder); set_run_font(r4, 12)
    r5 = p.add_run(); r5._element.append(fc("end"))


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def ensure_styles(doc):
    st = doc.styles
    # Document default font: the template default is Liberation Serif; Word renders it as Times New Roman anyway.
    rpr = doc.styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr"))
    f = rpr.find(qn("w:rFonts"))
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        f.set(qn(a), FONT)
    specs = [("Heading 1", 14, 0, WD_ALIGN_PARAGRAPH.CENTER, 0, 18),
             ("Heading 2", 13, 1, WD_ALIGN_PARAGRAPH.LEFT, 14, 6),
             ("Heading 3", 12, 2, WD_ALIGN_PARAGRAPH.LEFT, 10, 4)]
    for name, size, lvl, align, before, after in specs:
        try:
            s = st[name]
        except KeyError:
            s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        s.base_style = st["Normal"]
        s.font.name, s.font.size, s.font.bold, s.font.color.rgb = FONT, Pt(size), True, RGBColor(0, 0, 0)
        s.font.italic = name == "Heading 3"
        pf = s.paragraph_format
        pf.alignment, pf.space_before, pf.space_after, pf.keep_with_next = align, Pt(before), Pt(after), True
        pf.line_spacing = 1.15
        ppr = s.element.get_or_add_pPr()
        for old in ppr.findall(qn("w:outlineLvl")):
            ppr.remove(old)
        o = OxmlElement("w:outlineLvl"); o.set(qn("w:val"), str(lvl)); ppr.append(o)
    for name in ("FigCaption", "TabCaption"):
        if name not in [x.name for x in st]:
            s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = st["Normal"]
            s.font.name, s.font.size = FONT, Pt(10.5)
            s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            s.paragraph_format.space_after = Pt(10 if name == "FigCaption" else 4)
            s.paragraph_format.space_before = Pt(2 if name == "FigCaption" else 8)
            s.paragraph_format.line_spacing = 1.15
            s.paragraph_format.keep_with_next = name == "TabCaption"
            ppr = s.element.get_or_add_pPr()
            o = OxmlElement("w:outlineLvl"); o.set(qn("w:val"), "9"); ppr.append(o)


def render_equation(tex, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(0.01, 0.01))
    with matplotlib.rc_context({"mathtext.fontset": "stix", "font.family": "STIXGeneral"}):   # Times-like, matches the body text
        fig.text(0, 0, f"${tex}$", fontsize=15)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=False, facecolor="white")
    plt.close(fig)


def shade(cell, color):
    tcpr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color)
    tcpr.append(sh)


def set_borders(table):
    tblpr = table._element.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "808080")
        b.append(e)
    tblpr.append(b)


# ------------------------------------------------------------------ cover and template
def prepare_template():
    doc = docx.Document(str(TEMPLATE))
    body = doc.element.body
    paras = doc.paragraphs
    company = next(i for i, p in enumerate(paras) if p.text.strip().startswith("Company"))
    keep_until = paras[company]._element
    started = False
    for el in list(body):
        if el is keep_until:
            started = True
            continue
        if started and el.tag != qn("w:sectPr"):
            body.remove(el)
    for p in doc.paragraphs:
        t = p.text.strip()
        for old, new in COVER.items():
            if t == old and p.runs:
                runs = [r for r in p.runs if r.text.strip()]
                runs[0].text = new
                for r in runs[1:]:
                    r.text = ""
    # The report title takes two lines on the cover, so drop two of the template's empty spacer paragraphs
    # between the student name and the department; otherwise the semester line spills onto page 2.
    paras = doc.paragraphs
    name_i = next(i for i, p in enumerate(paras) if p.text.strip() == COVER["Student Name"])
    dept_i = next(i for i, p in enumerate(paras) if p.text.strip() == "AI and Computer Engineering")
    blanks = [p for p in paras[name_i + 1:dept_i] if not p.text.strip() and not p._element.xpath(".//w:drawing")]
    for p in blanks[:2]:
        p._element.getparent().remove(p._element)
    info_paras = [p for p in doc.paragraphs if re.match(r"(Project Title:|Student Intern:|Supervisor Name:|Company:)", p.text.strip())]
    for p, (label, value) in zip(info_paras, INFO):
        runs = p.runs
        runs[0].text = label
        for r in runs[1:]:
            r.text = ""
        r = p.add_run(value); set_run_font(r, 12, italic=True)
    return doc


# ------------------------------------------------------------------ main build
def build():
    text = read_sources()
    refs, text = parse_refs(text)
    labels, cites = number_things(text)
    missing = [c for c in cites if c not in refs]
    if missing:
        raise SystemExit(f"citations without a reference entry: {missing}")
    unused = [k for k in refs if k not in cites]
    doc = prepare_template()
    ensure_styles(doc)

    lines = text.split("\n")
    i, para_buf, in_front = 0, [], True

    def flush():
        nonlocal para_buf
        if para_buf:
            p = doc.add_paragraph()
            para_fmt(p)
            add_inline(p, " ".join(s.strip() for s in para_buf), cites, labels)
            para_buf = []

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            flush(); i += 1; continue
        if s.startswith("# "):
            flush()
            title = s[2:].strip()
            if not in_front or title.startswith("Chapter"):
                pass
            p = doc.add_paragraph(style="Heading 1")
            p.paragraph_format.page_break_before = title != "Abstract"
            if title == "Abstract":                       # sits under the project-info block, as in the template
                p.paragraph_format.space_before = Pt(30)
            if "|" in title:
                a, b = [x.strip() for x in title.split("|", 1)]
                r = p.add_run(a); set_run_font(r, 14, bold=True)
                r.add_break(WD_BREAK.LINE)
                r = p.add_run(b); set_run_font(r, 14, bold=True)
                in_front = False
            else:
                r = p.add_run(title); set_run_font(r, 14, bold=True)
        elif s.startswith("### "):
            flush(); p = doc.add_paragraph(style="Heading 3"); r = p.add_run(s[4:]); set_run_font(r, 12, bold=True, italic=True)
        elif s.startswith("## "):
            flush(); p = doc.add_paragraph(style="Heading 2"); r = p.add_run(s[3:]); set_run_font(r, 13, bold=True)
        elif s.startswith("@pagebreak"):
            flush(); page_break(doc)
        elif s in ("@toc", "@lof", "@lot"):
            flush()
            p = doc.add_paragraph(); para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.15)
            instr = {"@toc": 'TOC \\o "1-3" \\h \\z \\u', "@lof": 'TOC \\h \\z \\t "FigCaption,1"',
                     "@lot": 'TOC \\h \\z \\t "TabCaption,1"'}[s]
            add_field(p, instr)
        elif s.startswith("!fig "):
            flush()
            path, cap, width, label = [x.strip() for x in s[5:].split("|")]
            img = ROOT / path
            p = doc.add_paragraph(); para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2, line=1.0, keep_next=True)
            p.add_run().add_picture(str(img), width=Cm(float(width)))
            c = doc.add_paragraph(style="FigCaption")
            r = c.add_run(f"Figure {labels['fig:' + label]}: "); set_run_font(r, 10.5, bold=True)
            add_inline(c, cap, cites, labels, size=10.5)
        elif s.startswith("!eq "):
            flush()
            tex, label = [x.strip() for x in s[4:].rsplit("|", 1)]
            png = EQ_DIR / f"{label}.png"
            render_equation(tex, png)
            p = doc.add_paragraph(); para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=4, after=8, line=1.0)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(8.2), WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(16.4), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            from PIL import Image
            w, h = Image.open(png).size
            p.add_run().add_picture(str(png), height=Cm(min(1.15, h / 300 * 2.54 * 0.95)))
            r = p.add_run(f"\t({labels['eq:' + label]})"); set_run_font(r, 12)
        elif s.startswith("!table "):
            flush()
            cap, label = [x.strip() for x in s[7:].rsplit("|", 1)]
            if f"tab:{label}" in labels:
                c = doc.add_paragraph(style="TabCaption")
                r = c.add_run(f"Table {labels['tab:' + label]}: "); set_run_font(r, 10.5, bold=True)
            else:                                           # front-matter table: unnumbered, not in the List of Tables
                c = doc.add_paragraph(); para_fmt(c, align=WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4, line=1.15, keep_next=True)
            add_inline(c, cap, cites, labels, size=10.5)
            rows = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [x.strip() for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", x) for x in cells):
                    rows.append(cells)
                i += 1
            ncol = len(rows[0])
            t = doc.add_table(rows=len(rows), cols=ncol)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_borders(t)
            for ri, row in enumerate(rows):
                for ci in range(ncol):
                    cell = t.cell(ri, ci)
                    cp = cell.paragraphs[0]
                    para_fmt(cp, align=WD_ALIGN_PARAGRAPH.LEFT, after=1, line=1.0)
                    val = row[ci] if ci < len(row) else ""
                    if ri == 0:
                        rr = cp.add_run(val); set_run_font(rr, 10, bold=True); shade(cell, "DCE6F2")
                    else:
                        add_inline(cp, val, cites, labels, size=10)
            sp = doc.add_paragraph(); para_fmt(sp, after=4, line=1.0)
            continue
        elif re.match(r"^(- |\d+\. )", s):
            flush()
            num = not s.startswith("- ")
            content = re.sub(r"^(- |\d+\. )", "", s)
            p = doc.add_paragraph(); para_fmt(p, after=3)
            p.paragraph_format.left_indent = Cm(1.0); p.paragraph_format.first_line_indent = Cm(-0.6)
            lead = re.match(r"^(\d+)\. ", s).group(1) + ".\t" if num else "•\t"
            r = p.add_run(lead); set_run_font(r, 12)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
            add_inline(p, content, cites, labels)
        elif s.startswith("@references"):
            flush()
            for n, key in enumerate(cites, 1):
                p = doc.add_paragraph(); para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=6, line=1.15)
                p.paragraph_format.left_indent = Cm(1.0); p.paragraph_format.first_line_indent = Cm(-1.0)
                p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
                r = p.add_run(f"[{n}]\t"); set_run_font(r, 11)
                add_inline(p, refs[key], cites, labels, size=11)
        elif s.startswith("@center "):
            flush()
            p = doc.add_paragraph(); para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER)
            add_inline(p, s[8:], cites, labels)
        else:
            para_buf.append(s)
        i += 1
    flush()
    doc.save(str(OUT_DOCX))
    print("saved", OUT_DOCX.name, "| figures", sum(k.startswith("fig") for k in labels),
          "| tables", sum(k.startswith("tab") for k in labels), "| refs", len(cites), "| unused refs", unused)


if __name__ == "__main__":
    build()
    if "--no-pdf" not in sys.argv:
        subprocess.run([sys.executable, str(HERE / "word2pdf.py"), str(OUT_DOCX), str(OUT_PDF), str(OUT_DOCX)], check=True)
