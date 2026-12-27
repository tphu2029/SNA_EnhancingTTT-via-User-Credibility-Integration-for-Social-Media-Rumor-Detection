"""
Dựng file Word trên khung "Technical Report" của giảng viên (archive/reports/MauBaoCao_UNKN_Lab.docx).

Dùng chung cho build_report_v3.py và build_script_v3.py. Trong mọi chuỗi: **đậm**, __nghiêng__, ~chỉ số dưới~.
"""
import copy
import io
import re
from pathlib import Path
from xml.sax.saxutils import escape

import docx
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "archive/reports/MauBaoCao_UNKN_Lab.docx"
FIGURES = ROOT / "results/figures"

TEXT_WIDTH = 9026          # bề rộng phần chữ của khung (1/20 pt)
INK, ACCENT = "1F3A5F", "2F5D8C"
HEAD_FILL, HIGHLIGHT_FILL, BOX_FILL = "DCE6F1", "EAF3E6", "F3F6FA"
# Vị trí các đoạn có đánh dấu đầu dòng trong khung: lấy nguyên định dạng danh sách của giảng viên.
LISTS = {"info": 3, "member": 8, "bullet": 27}

MARKUP = re.compile(r"\*\*(.+?)\*\*|__(.+?)__|~(.+?)~")
ALIGN = {"l": WD_ALIGN_PARAGRAPH.LEFT, "c": WD_ALIGN_PARAGRAPH.CENTER, "r": WD_ALIGN_PARAGRAPH.RIGHT}


# ---------- công thức (OMML) ----------
def sym(text, plain=False):
    style = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return (f'<m:r>{style}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
            f'<m:t xml:space="preserve">{escape(text)}</m:t></m:r>')


def low(base, index):
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{index}</m:sub></m:sSub>"


def high(base, index):
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{index}</m:sup></m:sSup>"


def frac(top, bottom):
    return f"<m:f><m:num>{top}</m:num><m:den>{bottom}</m:den></m:f>"


def total(under, body):
    return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/></m:naryPr>'
            f"<m:sub>{under}</m:sub><m:sup/><m:e>{body}</m:e></m:nary>")


def under(base, limit):
    return f"<m:limLow><m:e>{base}</m:e><m:lim>{limit}</m:lim></m:limLow>"


class Report:
    def __init__(self, tables=(), figures=()):
        """tables, figures: khoá của các bảng/hình theo thứ tự xuất hiện, để nhắc trước được số của chúng."""
        self.doc = docx.Document(str(TEMPLATE))
        self.lists = {name: copy.deepcopy(self.doc.paragraphs[i]._p.pPr) for name, i in LISTS.items()}
        body = self.doc.element.body
        for element in list(body)[:-1]:
            body.remove(element)
        margins = body[-1].find(qn("w:pgMar"))
        margins.set(qn("w:gutter"), margins.get(qn("w:gutter"), "0"))      # khung xuất từ Google Docs thiếu thuộc tính này
        self.numbers = {**{("Bảng", k): i for i, k in enumerate(tables, 1)},
                        **{("Hình", k): i for i, k in enumerate(figures, 1)}}
        self.placed = {"Bảng": 0, "Hình": 0}

    # ---------- chữ ----------
    def write(self, paragraph, text, size=None, color=None, bold=None):
        position = 0
        for match in [*MARKUP.finditer(text), None]:
            plain = text[position:match.start() if match else len(text)]
            pieces = [(plain, {})] if plain else []
            if match:
                kind = next(i for i in (1, 2, 3) if match.group(i) is not None)
                pieces.append((match.group(kind), {1: {"bold": True}, 2: {"italic": True}, 3: {"subscript": True}}[kind]))
                position = match.end()
            for content, style in pieces:
                run = paragraph.add_run(content)
                run.font.size = Pt(size) if size else None
                run.bold = style.get("bold", bold)
                run.italic = style.get("italic")
                run.font.subscript = style.get("subscript")
                if color:
                    run.font.color.rgb = RGBColor.from_string(color)
        return paragraph

    def heading(self, text, level, new_page=False):
        paragraph = self.doc.add_paragraph(style=f"Heading {level}")
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.page_break_before = new_page or None
        return self.write(paragraph, text, size=16 if level == 1 else None)

    def title(self, text):
        return self.write(self.doc.add_paragraph(style="Title"), text)

    def para(self, text, after=6, align="justify", size=None, keep_next=False, color=None):
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if align == "justify" else ALIGN[align]
        paragraph.paragraph_format.space_after = Pt(after)
        paragraph.paragraph_format.keep_with_next = keep_next
        return self.write(paragraph, text, size=size, color=color)

    def item(self, text, kind="bullet", after=3, keep_next=False):
        paragraph = self.doc.add_paragraph()
        paragraph._p.insert(0, copy.deepcopy(self.lists[kind]))
        paragraph.paragraph_format.space_after = Pt(after)
        paragraph.paragraph_format.keep_with_next = keep_next or None
        return self.write(paragraph, text)

    def note(self, text, after=8):
        return self.para(text, after=after, size=9, color="555555")

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            paragraph = self.doc.add_paragraph()
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(line)
            run.font.name, run.font.size = "Consolas", Pt(8.5)
        paragraph.paragraph_format.space_after = Pt(8)

    def equation(self, omml, number):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(6)
        stops = paragraph.paragraph_format.tab_stops
        stops.add_tab_stop(Pt(TEXT_WIDTH / 40), WD_TAB_ALIGNMENT.CENTER)
        stops.add_tab_stop(Pt(TEXT_WIDTH / 20), WD_TAB_ALIGNMENT.RIGHT)
        paragraph.add_run("\t")
        paragraph._p.append(parse_xml(f"<m:oMath {nsdecls('m', 'w')}>{omml}</m:oMath>"))
        paragraph.add_run(f"\t({number})")

    # ---------- số bảng, số hình ----------
    def ref(self, kind, key):
        return f"{kind} {self.numbers[kind, key]}"

    def caption(self, kind, key, text, prefix=""):
        """prefix: dùng cho phụ lục (Bảng A1, A2...), đánh số riêng."""
        if prefix:
            label = f"{kind} {prefix}"
        else:
            self.placed[kind] += 1
            assert self.numbers[kind, key] == self.placed[kind], f"{kind} '{key}' không đúng thứ tự đã khai báo"
            label = self.ref(kind, key)
        paragraph = self.doc.add_paragraph()
        above = kind == "Bảng"
        paragraph.alignment = ALIGN["l" if above else "c"]
        paragraph.paragraph_format.space_before = Pt(8 if above else 3)
        paragraph.paragraph_format.space_after = Pt(4 if above else 10)
        paragraph.paragraph_format.keep_with_next = above
        if not above:
            list(self.doc.element.body.iter(qn("wp:docPr")))[-1].set("descr", MARKUP.sub(r"\1\2\3", text))
        return self.write(paragraph, f"**{label}.** {text}", size=10)

    def figure(self, name, width_cm, crop=None):
        """crop: (trái, trên, phải, dưới) theo tỷ lệ 0-1 của ảnh gốc."""
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = ALIGN["c"]
        paragraph.paragraph_format.space_before = Pt(4)
        paragraph.paragraph_format.keep_with_next = True
        source = str(FIGURES / name)
        if crop:
            image, source = Image.open(source), io.BytesIO()
            image.crop([round(v * image.size[i % 2]) for i, v in enumerate(crop)]).save(source, "PNG")
        paragraph.add_run().add_picture(source, width=Cm(width_cm))

    # ---------- bảng ----------
    def _table(self, n_rows, widths, borders, split=False):
        table = self.doc.add_table(rows=n_rows, cols=len(widths))
        table.autofit = False
        properties = table._tbl.tblPr
        total_width, layout = properties.find(qn("w:tblW")), properties.find(qn("w:tblLayout"))
        total_width.set(qn("w:w"), str(sum(widths)))
        total_width.set(qn("w:type"), "dxa")
        layout.addprevious(parse_xml(f'<w:tblBorders {nsdecls("w")}>{borders}</w:tblBorders>'))
        layout.addnext(parse_xml(
            f'<w:tblCellMar {nsdecls("w")}><w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
            f'<w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'))
        for column, width in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths):
            column.set(qn("w:w"), str(width))
        for row in table.rows:
            if not split:
                row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell, width in zip(row.cells, widths):
                cell.width = Pt(width / 20)
        return table

    @staticmethod
    def _fill(cell, color):
        cell._tc.get_or_add_tcPr().append(
            parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{color}"/>'))

    def table(self, header, rows, widths, align=None, highlight=(), size=9, gap=8, keep=True):
        """widths tính theo tỷ lệ, tự co về đúng bề rộng trang; highlight: chỉ số các hàng cần tô."""
        scale = TEXT_WIDTH / sum(widths)
        widths = [round(w * scale) for w in widths]
        align = align or "l" + "c" * (len(widths) - 1)
        line = lambda side, weight, color: f'<w:{side} w:val="single" w:sz="{weight}" w:space="0" w:color="{color}"/>'
        table = self._table(len(rows) + 1, widths,
                            line("top", 8, INK) + line("bottom", 8, INK) + line("insideH", 4, "C9D3DF"))
        for r, values in enumerate([header, *rows]):
            for c, value in enumerate(values):
                cell = table.cell(r, c)
                paragraph = cell.paragraphs[0]
                paragraph.alignment = ALIGN[align[c]]
                paragraph.paragraph_format.line_spacing = 1.0
                paragraph.paragraph_format.keep_with_next = keep and r < len(rows)
                self.write(paragraph, str(value), size=size, bold=True if r == 0 else None, color=INK if r == 0 else None)
                if r == 0 or r - 1 in highlight:
                    self._fill(cell, HEAD_FILL if r == 0 else HIGHLIGHT_FILL)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        self._gap(gap)
        return table

    def box(self, items, size=10.5, gap=8, spacing=1.08, after=3, split=False):
        """Khung tô nền; items: danh sách (nhãn, nội dung); split: cho phép ngắt khung sang trang sau."""
        table = self._table(1, [TEXT_WIDTH], f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{ACCENT}"/>', split)
        cell = table.cell(0, 0)
        self._fill(cell, BOX_FILL)
        for i, (label, text) in enumerate(items):
            paragraph = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            paragraph.paragraph_format.space_after = Pt(after if i < len(items) - 1 else 0)
            paragraph.paragraph_format.line_spacing = spacing
            if label:
                self.write(paragraph, f"{label}: ", size=size, bold=True, color=INK)
            self.write(paragraph, text, size=size)
        self._gap(gap)

    def _gap(self, points):
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = Pt(points)

    def footer(self, left, middle):
        """Thay chữ ở chân trang của khung (mặc định giữ nguyên của giảng viên)."""
        texts = [t for t in self.doc.sections[0].footer._element.iter(qn("w:t"))]
        texts[0].text, texts[1].text = left, middle

    def save(self, path, title, author):
        self.doc.core_properties.title = title
        self.doc.core_properties.author = author
        for i, element in enumerate(self.doc.element.body.iter(qn("wp:docPr")), start=1):
            element.set("id", str(i))
        self.doc.save(str(path))
        print("saved", path)
