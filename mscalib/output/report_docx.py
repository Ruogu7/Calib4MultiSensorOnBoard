"""python-docx helpers for the Chinese validation report (styles, tables, figures, equations)."""
import math

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .omml import omath, omath_para

PASS, FAIL, NODATA, DIAG, WATCH, PARTIAL, OK, PASSED, FAILED = (
    '满足', '未满足', '无数据', '仅诊断', '需关注', '部分满足', '正常', '通过', '未通过')
FILL = {PASS: 'E2EFDA', OK: 'E2EFDA', PASSED: 'E2EFDA', FAIL: 'FBE2D5', FAILED: 'FBE2D5',
        NODATA: 'EDEDED', DIAG: 'EDEDED', WATCH: 'FFF2CC', PARTIAL: 'FFF2CC'}
HEADER_FILL = 'D9E2F3'
TEXT_WIDTH_CM = 16.4
_ALIGN = {'l': WD_ALIGN_PARAGRAPH.LEFT, 'c': WD_ALIGN_PARAGRAPH.CENTER, 'r': WD_ALIGN_PARAGRAPH.RIGHT}


def fmt(value, scale=1.0, digits=2):
    try:
        number = float(value) * scale
    except (TypeError, ValueError):
        return '—'
    return f'{number:.{digits}f}' if math.isfinite(number) else '—'


def span(values, scale=1.0, digits=2):
    values = [float(v) * scale for v in values if v is not None and math.isfinite(float(v))]
    if not values:
        return '—'
    low, high = min(values), max(values)
    return f'{low:.{digits}f}' if abs(high - low) < 0.5 * 10 ** -digits else f'{low:.{digits}f}–{high:.{digits}f}'


def judge(value, limit):
    if value is None:
        return NODATA
    return PASS if float(value) <= float(limit) else FAIL


def aggregate(judgements):
    judgements = list(judgements)
    measured = [j for j in judgements if j in (PASS, FAIL)]
    if not measured:
        return NODATA
    if all(j == PASS for j in measured):
        return PASS if len(measured) == len(judgements) else PARTIAL
    if all(j == FAIL for j in measured):
        return FAIL
    return PARTIAL


def rich(paragraph, text, bold=False):
    """Append text with $inline math$ and **bold** markup to a paragraph."""
    parts = str(text).split('$')
    if len(parts) % 2 == 0:
        raise ValueError('Unbalanced $ in report text: ' + str(text))
    for i, part in enumerate(parts):
        if i % 2:
            paragraph._p.append(omath(part))
            continue
        for j, chunk in enumerate(part.split('**')):
            if chunk:
                paragraph.add_run(chunk).bold = bold or bool(j % 2)
    return paragraph


def shade(cell, fill):
    properties = cell._tc.get_or_add_tcPr()
    for old in properties.findall(qn('w:shd')):
        properties.remove(old)
    element = OxmlElement('w:shd')
    element.set(qn('w:val'), 'clear')
    element.set(qn('w:color'), 'auto')
    element.set(qn('w:fill'), fill)
    # Keep CT_TcPr child order valid: shd precedes noWrap/tcMar/.../vAlign.
    for tag in ('w:noWrap', 'w:tcMar', 'w:textDirection', 'w:tcFitText', 'w:vAlign', 'w:hideMark'):
        successor = properties.find(qn(tag))
        if successor is not None:
            successor.addprevious(element)
            return
    properties.append(element)


def _fonts(style, latin, east_asian):
    properties = style.element.get_or_add_rPr()
    fonts = properties.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts')
        properties.insert(0, fonts)
    for key in ('w:ascii', 'w:hAnsi', 'w:cs'):
        fonts.set(qn(key), latin)
    fonts.set(qn('w:eastAsia'), east_asian)
    for key in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        if fonts.get(qn(key)) is not None:
            del fonts.attrib[qn(key)]


def _field(paragraph, instruction, placeholder=''):
    for kind in ('begin', None, 'separate', 'text', 'end'):
        run = paragraph.add_run()
        if kind is None:
            node = OxmlElement('w:instrText')
            node.set(qn('xml:space'), 'preserve')
            node.text = instruction
            run._r.append(node)
        elif kind == 'text':
            run.text = placeholder
        else:
            node = OxmlElement('w:fldChar')
            node.set(qn('w:fldCharType'), kind)
            run._r.append(node)


class ReportDocument:
    def __init__(self, header_text):
        self.doc = Document()
        section = self.doc.sections[0]
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.3)
        section.top_margin, section.bottom_margin = Cm(2.4), Cm(2.2)
        section.header_distance = section.footer_distance = Cm(1.2)
        self._styles()
        header = section.header.paragraphs[0]
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = header.add_run(header_text)
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _field(footer, 'PAGE', '1')
        self.label = '0'
        self.counts = dict(eq=0, fig=0, tab=0)

    def _styles(self):
        styles = self.doc.styles
        normal = styles['Normal']
        normal.font.size = Pt(10.5)
        _fonts(normal, 'Times New Roman', '宋体')
        form = normal.paragraph_format
        form.line_spacing, form.space_before, form.space_after = 1.3, Pt(0), Pt(4)
        for level, size in ((1, 15), (2, 13), (3, 11.5)):
            style = styles[f'Heading {level}']
            style.font.size = Pt(size)
            style.font.bold, style.font.italic = True, False
            style.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
            _fonts(style, 'Times New Roman', '黑体')
            form = style.paragraph_format
            form.space_before, form.space_after = Pt(14 if level == 1 else 9), Pt(6 if level == 1 else 4)
            form.keep_with_next, form.line_spacing, form.first_line_indent = True, 1.2, Pt(0)
            form.page_break_before = level == 1
        specs = (('BodyText2', 10.5, 21, 1.3, 4), ('TableText', 9, 0, 1.05, 0), ('CaptionText', 9.5, 0, 1.15, 6),
                 ('NoteText', 9, 0, 1.2, 6), ('WhereText', 10, 0, 1.25, 1), ('BulletText', 10.5, 0, 1.3, 3))
        for name, size, indent, spacing, after in specs:
            style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            style.base_style = normal
            style.font.size = Pt(size)
            form = style.paragraph_format
            form.first_line_indent, form.line_spacing, form.space_after = Pt(indent), spacing, Pt(after)
        _fonts(styles['CaptionText'], 'Times New Roman', '黑体')
        styles['CaptionText'].font.bold = True
        styles['CaptionText'].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        styles['NoteText'].font.color.rgb = RGBColor(0x59, 0x59, 0x59)
        form = styles['WhereText'].paragraph_format
        form.left_indent, form.first_line_indent = Pt(42), Pt(-21)
        form = styles['BulletText'].paragraph_format
        form.left_indent, form.first_line_indent = Pt(21), Pt(-12)

    # ------------------------------------------------------------- structure
    def chapter(self, text, label):
        self.label = label
        self.counts = dict(eq=0, fig=0, tab=0)
        return self.doc.add_heading(text, 1)

    def section(self, text, level=2):
        return self.doc.add_heading(text, level)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def toc(self):
        paragraph = self.doc.add_paragraph()
        _field(paragraph, 'TOC \\o "1-2" \\h \\z \\u', '（在 Word 中按 F9 或右键“更新域”生成目录）')

    def request_field_update(self):
        settings = self.doc.settings.element
        node = settings.find(qn('w:updateFields'))
        if node is None:
            node = OxmlElement('w:updateFields')
            successors = ('w:hdrShapeDefaults', 'w:footnotePr', 'w:endnotePr', 'w:compat', 'w:docVars', 'w:rsids',
                          'm:mathPr', 'w:attachedSchema', 'w:themeFontLang', 'w:clrSchemeMapping',
                          'w:doNotIncludeSubdocsInStats', 'w:doNotAutoCompressPictures', 'w:forceUpgrade',
                          'w:captions', 'w:readModeInkLockDown', 'w:smartTagType', 'w:shapeDefaults',
                          'w:doNotEmbedSmartTags', 'w:decimalSymbol', 'w:listSeparator')
            for tag in successors:
                successor = settings.find(qn(tag))
                if successor is not None:
                    successor.addprevious(node)
                    break
            else:
                settings.append(node)
        node.set(qn('w:val'), 'true')

    # ------------------------------------------------------------------ text
    def para(self, text, style='BodyText2', align=None, bold=False, size=None, color=None):
        paragraph = self.doc.add_paragraph(style=style)
        if align:
            paragraph.alignment = _ALIGN[align]
        rich(paragraph, text, bold)
        for run in paragraph.runs:
            if size:
                run.font.size = Pt(size)
            if color:
                run.font.color.rgb = RGBColor.from_string(color)
        return paragraph

    def note(self, text):
        return self.para(text, 'NoteText')

    def bullets(self, items):
        for item in items:
            paragraph = self.doc.add_paragraph(style='BulletText')
            paragraph.add_run('•\u2002')
            rich(paragraph, item)

    def where(self, items):
        self.para('式中：', 'NoteText').paragraph_format.space_after = Pt(1)
        for symbol, meaning in items:
            paragraph = self.doc.add_paragraph(style='WhereText')
            rich(paragraph, f'${symbol}$：{meaning}')
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    def equation(self, latex):
        self.counts['eq'] += 1
        label = f'({self.label}-{self.counts["eq"]})'
        table = self.doc.add_table(rows=1, cols=3)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        for column, width in zip(table.columns, (0.7, 14.0, 1.7)):
            column.width = Cm(width)
        for cell, width in zip(table.rows[0].cells, (0.7, 14.0, 1.7)):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        middle = table.cell(0, 1).paragraphs[0]
        middle.paragraph_format.first_line_indent = Pt(0)
        middle.paragraph_format.space_before = middle.paragraph_format.space_after = Pt(2)
        middle._p.append(omath_para(latex))
        number = table.cell(0, 2).paragraphs[0]
        number.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        number.paragraph_format.first_line_indent = Pt(0)
        number.add_run(label).font.size = Pt(9.5)
        return label

    # ---------------------------------------------------------------- tables
    def table(self, caption, header, rows, widths, align=None, judge_col=None, note=None, fills=None, font=None):
        if sum(widths) > TEXT_WIDTH_CM + 1e-6:
            raise ValueError(f'Table "{caption}" is wider than the text block')
        self.counts['tab'] += 1
        label = f'表{self.label}-{self.counts["tab"]}'
        caption_paragraph = self.doc.add_paragraph(style='CaptionText')
        rich(caption_paragraph, f'{label}  {caption}')
        caption_paragraph.paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=len(rows) + 1, cols=len(header))
        table.style = 'Table Grid'
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        for column, width in zip(table.columns, widths):
            column.width = Cm(width)
        for i, values in enumerate([header] + list(rows)):
            row = table.rows[i]
            properties = row._tr.get_or_add_trPr()
            properties.append(OxmlElement('w:cantSplit'))
            if i == 0:
                properties.append(OxmlElement('w:tblHeader'))
            for j, value in enumerate(values):
                cell = row.cells[j]
                cell.width = Cm(widths[j])
                paragraph = cell.paragraphs[0]
                paragraph.style = self.doc.styles['TableText']
                paragraph.alignment = _ALIGN['c' if i == 0 else (align[j] if align else 'l')]
                rich(paragraph, value, bold=i == 0)
                if font:
                    for run in paragraph.runs:
                        run.font.size = Pt(font)
                fill = HEADER_FILL if i == 0 else None
                if i and judge_col is not None and j == judge_col:
                    fill = FILL.get(str(value), fill)
                if i and fills:
                    fill = fills(i - 1, j, value) or fill
                if fill:
                    shade(cell, fill)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        if note:
            self.note(note)
        else:
            self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return label

    def figure(self, path, caption, width_cm=15.5):
        if path is None:
            return None
        self.counts['fig'] += 1
        label = f'图{self.label}-{self.counts["fig"]}'
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
        rich(self.doc.add_paragraph(style='CaptionText'), f'{label}  {caption}')
        return label

    def save(self, path):
        self.doc.save(str(path))
