"""Small formatting helpers for building the course paper with python-docx."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_FONT_CN = "宋体"
BODY_FONT_EN = "Times New Roman"
HEAD_FONT_CN = "黑体"
INLINE_RE = re.compile(r"(\*\*.+?\*\*|_\{[^{}]+\}|\^\{[^{}]+\})")


def set_run_font(run, size=12, bold=False, italic=False, cn=BODY_FONT_CN, en=BODY_FONT_EN,
                 color=None, sup=False, sub=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:cs"), en)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    if sup:
        run.font.superscript = True
    if sub:
        run.font.subscript = True
    return run


def add_markup_runs(paragraph, text, size=12, bold=False, cn=BODY_FONT_CN, en=BODY_FONT_EN,
                    color=None, italic=False):
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos:m.start()])
            set_run_font(r, size=size, bold=bold, cn=cn, en=en, color=color, italic=italic)
        tok = m.group(0)
        if tok.startswith("**"):
            r = paragraph.add_run(tok[2:-2])
            set_run_font(r, size=size, bold=True, cn=cn, en=en, color=color, italic=italic)
        elif tok.startswith("_{"):
            r = paragraph.add_run(tok[2:-1])
            set_run_font(r, size=size, bold=bold, cn=cn, en=en, color=color, sub=True, italic=italic)
        else:
            r = paragraph.add_run(tok[2:-1])
            set_run_font(r, size=size, bold=bold, cn=cn, en=en, color=color, sup=True, italic=italic)
        pos = m.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        set_run_font(r, size=size, bold=bold, cn=cn, en=en, color=color, italic=italic)
    return paragraph


def set_para_border_bottom(paragraph, sz=6, color="808080"):
    p_pr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    p_pr.append(pbdr)


def set_cell_shading(cell, fill="F2F2F2"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_table_three_line(table):
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, val, sz in (("top", "single", "12"), ("bottom", "single", "12"),
                          ("left", "nil", "0"), ("right", "nil", "0"),
                          ("insideH", "nil", "0"), ("insideV", "nil", "0")):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        if val != "nil":
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        borders.append(el)
    tbl_pr.append(borders)
    # header row bottom border
    for cell in table.rows[0].cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        tcb = OxmlElement("w:tcBorders")
        b = OxmlElement("w:bottom")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "6")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "000000")
        tcb.append(b)
        tc_pr.append(tcb)


def set_repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_margins(table, top=30, bottom=30, left=60, right=60):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def add_page_field(paragraph):
    run = paragraph.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)
    set_run_font(run, size=9, color="555555")


class Paper:
    def __init__(self, template_path: str | Path, github_url: str, publish_journal: str,
                 submit_date: tuple = (2026, 12, 23)):
        self.doc = Document(str(template_path))
        self.github_url = github_url
        self.publish_journal = publish_journal
        self.submit_date = submit_date
        self.figure_no = 0
        self.table_no = 0
        self.eq_no = 0
        self._prepare_cover()
        self._prepare_styles_footer()

    # ---------------- cover ----------------
    def _prepare_cover(self):
        d = self.doc
        ps = list(d.paragraphs)  # original paragraph objects, fixed indices
        # title
        p3 = ps[3]
        p3.runs[0].text = "融合混合启发式搜索与大模型语义引导\n的知识图谱多跳推理方法"
        p3.runs[0].font.size = Pt(21)
        for r in p3.runs[1:]:
            r._r.getparent().remove(r._r)

        def fill_field(p, value):
            underlined = [r for r in p.runs if r.underline]
            if not underlined:
                return
            underlined[0].text = f"  {value}  "
            for r in underlined[1:]:
                r.text = ""

        fill_field(ps[9], "软件工程")
        fill_field(ps[10], "蔡波")
        fill_field(ps[11], "202425220201")
        fill_field(ps[13], self.github_url)
        for r in ps[13].runs:
            if r.underline:
                r.font.size = Pt(11.5)
        fill_field(ps[14], self.publish_journal)

        # rebuild date paragraph (original index 15)
        p15 = ps[15]
        for r in list(p15.runs):
            r._r.getparent().remove(r._r)
        y, m, day = self.submit_date
        specs = [("提交日期：", False), (f"    {y}    ", True), ("年 ", False),
                 (f"  {m}  ", True), ("月 ", False), (f"  {day}  ", True), ("日", False)]
        for text, ul in specs:
            r = p15.add_run(text)
            set_run_font(r, size=15, bold=True, cn="宋体")
            r.underline = ul

        # remove template label, note, old body; add page break before body
        for p in [ps[4], ps[17]] + ps[19:]:
            p._p.getparent().remove(p._p)
        br_run = ps[18].add_run()
        br_run.add_break(WD_BREAK.PAGE)

    def _prepare_styles_footer(self):
        sec = self.doc.sections[0]
        sec.different_first_page_header_footer = True
        footer = sec.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = footer.add_run("— ")
        set_run_font(r, size=9, color="555555")
        add_page_field(footer)
        r2 = footer.add_run(" —")
        set_run_font(r2, size=9, color="555555")
        # default style
        st = self.doc.styles["Normal"]
        st.font.name = BODY_FONT_EN
        st.font.size = Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)

    # ---------------- text blocks ----------------
    def _new_para(self, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=None, before=0, after=0,
                  line=1.5, keep_next=False):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = align
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.line_spacing = line
        pf.keep_with_next = keep_next
        if first_indent is not None:
            pf.first_line_indent = Pt(first_indent)
        return p

    def title(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=6, line=1.25, keep_next=True)
        r = p.add_run(text)
        set_run_font(r, size=22, bold=True, cn=HEAD_FONT_CN)
        return p

    def authors(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=2, line=1.25)
        r = p.add_run(text)
        set_run_font(r, size=12, cn="仿宋", en="Times New Roman")
        return p

    def affiliation(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=8, line=1.25)
        r = p.add_run(text)
        set_run_font(r, size=9, cn="宋体")
        return p

    def abstract_cn(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=21, before=2, after=4, line=1.4)
        r = p.add_run("摘  要：")
        set_run_font(r, size=10.5, bold=True, cn=HEAD_FONT_CN)
        add_markup_runs(p, text, size=10.5)
        return p

    def keywords_cn(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=21, before=0, after=2, line=1.4)
        r = p.add_run("关键词：")
        set_run_font(r, size=10.5, bold=True, cn=HEAD_FONT_CN)
        add_markup_runs(p, text, size=10.5)
        return p

    def clc(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, first_indent=0, before=0, after=10, line=1.35)
        add_markup_runs(p, text, size=10.5)
        return p

    def english_title(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=3, line=1.25, keep_next=True)
        r = p.add_run(text)
        set_run_font(r, size=14, bold=True, en="Times New Roman", cn="Times New Roman")
        return p

    def english_meta(self, text, bold=False, size=9.5, before=0, after=0, align=WD_ALIGN_PARAGRAPH.CENTER):
        p = self._new_para(align=align, before=before, after=after, line=1.3)
        add_markup_runs(p, text, size=size, bold=bold, cn="Times New Roman", en="Times New Roman")
        return p

    def english_abstract(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=0, before=4, after=8, line=1.35)
        r = p.add_run("Abstract: ")
        set_run_font(r, size=10, bold=True, cn="Times New Roman", en="Times New Roman")
        add_markup_runs(p, text, size=10, cn="Times New Roman", en="Times New Roman")
        return p

    def h1(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=14, after=6, line=1.25, keep_next=True)
        r = p.add_run(text)
        set_run_font(r, size=16, bold=True, cn=HEAD_FONT_CN)
        # outline level 0
        p_pr = p._p.get_or_add_pPr()
        ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "0"); p_pr.append(ol)
        return p

    def h2(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=9, after=3, line=1.25, keep_next=True)
        r = p.add_run(text)
        set_run_font(r, size=13.5, bold=True, cn=HEAD_FONT_CN)
        p_pr = p._p.get_or_add_pPr()
        ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "1"); p_pr.append(ol)
        return p

    def h3(self, text):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=2, line=1.25, keep_next=True)
        r = p.add_run(text)
        set_run_font(r, size=12, bold=True, cn=HEAD_FONT_CN)
        return p

    def p(self, text, indent=True, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=0,
          line=1.5, first_chars=2):
        p = self._new_para(align=align, first_indent=(first_chars * size if indent else 0),
                           before=before, after=after, line=line)
        add_markup_runs(p, text, size=size)
        return p

    def bullet(self, text, size=12, line=1.5):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=0, before=0, after=0, line=line)
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-12)
        add_markup_runs(p, "· " + text, size=size)
        return p

    def equation(self, expr, label=None):
        self.eq_no += 1
        lines = expr.split("\n")
        if len(lines) == 1:
            p = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=3, after=3, line=1.3)
            tabs = p.paragraph_format.tab_stops
            tabs.add_tab_stop(Cm(7.25), WD_TAB_ALIGNMENT.CENTER)
            tabs.add_tab_stop(Cm(14.3), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            add_markup_runs(p, lines[0], size=10.5, en="Cambria Math", cn="宋体", italic=False)
            r2 = p.add_run("\t(" + str(self.eq_no) + ")")
            set_run_font(r2, size=10.5, cn="宋体")
            return p
        for i, line in enumerate(lines):
            if i < len(lines) - 1:
                p = self._new_para(align=WD_ALIGN_PARAGRAPH.CENTER, before=3 if i == 0 else 0, after=0, line=1.25)
                add_markup_runs(p, line, size=10.5, en="Cambria Math", cn="宋体", italic=False)
            else:
                p = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=3, line=1.25)
                tabs = p.paragraph_format.tab_stops
                tabs.add_tab_stop(Cm(7.25), WD_TAB_ALIGNMENT.CENTER)
                tabs.add_tab_stop(Cm(14.3), WD_TAB_ALIGNMENT.RIGHT)
                p.add_run("\t")
                add_markup_runs(p, line, size=10.5, en="Cambria Math", cn="宋体", italic=False)
                r2 = p.add_run("\t(" + str(self.eq_no) + ")")
                set_run_font(r2, size=10.5, cn="宋体")
        return p

    def figure(self, path, caption, width_cm=14.2):
        self.figure_no += 1
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2, line=1.15, keep_next=True)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        cap = self._new_para(align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=8, line=1.2)
        cap.paragraph_format.keep_together = True
        r = cap.add_run(f"图{self.figure_no}  {caption}")
        set_run_font(r, size=10.5, bold=True, cn=BODY_FONT_CN)
        return p

    def table(self, caption, headers, rows, font_size=9, note=None, col_align=None, col_widths=None):
        self.table_no += 1
        cap = self._new_para(align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3, line=1.2, keep_next=True)
        cap.paragraph_format.keep_together = True
        r = cap.add_run(f"表{self.table_no}  {caption}")
        set_run_font(r, size=10.5, bold=True, cn=BODY_FONT_CN)
        n_rows, n_cols = len(rows) + 1, len(headers)
        tbl = self.doc.add_table(rows=n_rows, cols=n_cols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = col_widths is None
        set_table_three_line(tbl)
        set_cell_margins(tbl)
        if col_widths is not None:
            tbl_pr = tbl._tbl.tblPr
            layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tbl_pr.append(layout)
            tbl_w = OxmlElement("w:tblW"); tbl_w.set(qn("w:w"), str(int(sum(col_widths) * 567))); tbl_w.set(qn("w:type"), "dxa"); tbl_pr.append(tbl_w)
            for row in tbl.rows:
                tr_pr = row._tr.get_or_add_trPr()
                cant = OxmlElement("w:cantSplit"); cant.set(qn("w:val"), "true"); tr_pr.append(cant)
                for j, w in enumerate(col_widths):
                    row.cells[j].width = Cm(w)
        for j, h in enumerate(headers):
            cell = tbl.cell(0, j)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            add_markup_runs(p, str(h), size=font_size, bold=True)
        set_repeat_header(tbl.rows[0])
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                cell = tbl.cell(i, j)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                if col_align and j < len(col_align):
                    al = col_align[j]
                else:
                    al = "left" if j == 0 else "center"
                p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                               "right": WD_ALIGN_PARAGRAPH.RIGHT}[al]
                p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.0
                add_markup_runs(p, str(val), size=font_size)
        # keep all rows (and the table note) on the same page
        for row in tbl.rows:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    cp.paragraph_format.keep_with_next = True
        if note:
            np_ = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=2, after=8, line=1.2)
            np_.paragraph_format.keep_together = True
            np_.paragraph_format.keep_with_next = False
            r = np_.add_run(note)
            set_run_font(r, size=8.5, color="444444")
        else:
            sp = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=2, line=1.0)
            sp.paragraph_format.space_after = Pt(4)
            set_run_font(sp.add_run(""), size=4)
        return tbl

    def code_block(self, title, lines):
        cap = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=5, after=2, line=1.2, keep_next=True)
        r = cap.add_run(title)
        set_run_font(r, size=10.5, bold=True, cn=HEAD_FONT_CN)
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = tbl.cell(0, 0)
        set_cell_shading(cell, "F5F5F2")
        tc_pr = cell._tc.get_or_add_tcPr()
        borders = OxmlElement("w:tcBorders")
        for edge in ("top", "left", "bottom", "right"):
            b = OxmlElement(f"w:{edge}")
            b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "4"); b.set(qn("w:space"), "0"); b.set(qn("w:color"), "999999")
            borders.append(b)
        tc_pr.append(borders)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        for k, line in enumerate(lines):
            if k > 0:
                p.add_run().add_break()
            r = p.add_run(line)
            set_run_font(r, size=9, cn="宋体", en="Consolas")
        sp = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=4, line=1.0)
        set_run_font(sp.add_run(""), size=4)
        return tbl

    def references(self, items):
        p = self._new_para(align=WD_ALIGN_PARAGRAPH.LEFT, before=14, after=6, line=1.25, keep_next=True)
        r = p.add_run("参 考 文 献")
        set_run_font(r, size=16, bold=True, cn=HEAD_FONT_CN)
        for i, item in enumerate(items, start=1):
            rp = self._new_para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=1, line=1.35)
            rp.paragraph_format.left_indent = Pt(21)
            rp.paragraph_format.first_line_indent = Pt(-21)
            r = rp.add_run(f"[{i}] ")
            set_run_font(r, size=10, cn="宋体")
            add_markup_runs(rp, item, size=10)

    def add_text(self, text, **kw):
        return self.p(text, **kw)

    def word_count(self):
        txt = "\n".join(p.text for p in self.doc.paragraphs)
        cn = len(re.findall(r"[\u4e00-\u9fff]", txt))
        en = len(re.findall(r"[A-Za-z]+", txt))
        return cn, en, len(txt)
