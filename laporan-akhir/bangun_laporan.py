"""Membangun laporan akhir gabungan (DOCX) dari berkas sumber per bab.

Format mengikuti pedoman KTI dengan margin proyek 2,5 cm: A4, Times New
Roman, spasi 1,5, justified, alinea menjorok 1 cm, subjudul dan blok
paragraf di bawahnya menjorok 1 cm, page break antar bab. Semua format
dipasang langsung pada paragraf dan run, bukan hanya lewat nama gaya.
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

SRC = Path(__file__).resolve().parent / "src"
FONT = "Times New Roman"


def setel_run(run, ukuran=12, bold=False):
    run.font.name = FONT
    run.font.size = Pt(ukuran)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), FONT)


def paragraf(doc, indent_kiri=0.0, first_line=1.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=1.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(indent_kiri)
    pf.first_line_indent = Cm(first_line) if first_line else None
    pf.space_after = Pt(0)
    pf.space_before = Pt(0)
    pf.line_spacing = spacing
    p.alignment = align
    return p


def tambah_teks(p, teks, ukuran=12):
    # pecah segmen **tebal**
    bagian = re.split(r"(\*\*.+?\*\*)", teks)
    for b in bagian:
        if not b:
            continue
        bold = b.startswith("**") and b.endswith("**")
        isi = b[2:-2] if bold else b
        isi = isi.replace("\\_", "_").replace("\\", "")
        isi = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", isi)
        r = p.add_run(isi)
        setel_run(r, ukuran=ukuran, bold=bold)


def judul_bab(doc, teks, pertama=False):
    if not pertama:
        doc.add_page_break()
    p = paragraf(doc, indent_kiri=0, first_line=0, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.5)
    r = p.add_run(teks.upper())
    setel_run(r, ukuran=13, bold=True)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 1.0


def judul_sub(doc, teks, level):
    p = paragraf(doc, indent_kiri=1.0, first_line=0, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.5)
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run(teks)
    setel_run(r, ukuran=12, bold=True)


def buat_tabel(doc, baris, indent_kiri=0.0):
    kolom = len(baris[0])
    t = doc.add_table(rows=0, cols=kolom)
    t.style = "Table Grid"
    for i, sel_baris in enumerate(baris):
        row = t.add_row()
        for j, isi in enumerate(sel_baris):
            cell = row.cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            teks = isi.replace("**", "").replace("\\_", "_").strip()
            r = p.add_run(teks)
            setel_run(r, ukuran=11, bold=(i == 0))
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 1.0


def proses_berkas(doc, path, bab_pertama=False):
    baris = path.read_text(encoding="utf-8").splitlines()
    indent = 0.0
    i = 0
    bab_sudah = bab_pertama
    while i < len(baris):
        mentah = baris[i].rstrip()
        s = mentah.strip()
        i += 1
        if not s or s.startswith("<a id") or s.startswith("**Isi:**"):
            continue
        # tabel markdown
        if s.startswith("|"):
            blok = []
            while s.startswith("|"):
                sel = [c.strip() for c in s.strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in sel):
                    blok.append(sel)
                if i < len(baris):
                    s = baris[i].strip()
                    i += 1
                else:
                    s = ""
            buat_tabel(doc, blok, indent)
            continue
        # judul dari README (## / ###)
        m = re.match(r"^##\s+(Bab\s+\d+\s+.*)$", s)
        if m:
            judul_bab(doc, m.group(1), pertama=not bab_sudah)
            bab_sudah = True
            indent = 0.0
            continue
        m = re.match(r"^###\s+(.*)$", s)
        if m:
            judul_sub(doc, m.group(1), 2)
            indent = 1.0
            continue
        # judul tebal dari dokumen bab
        m = re.match(r"^\*\*(BAB\s+\d+\s+.*|DAFTAR PUSTAKA)\*\*$", s)
        if m:
            judul_bab(doc, m.group(1), pertama=not bab_sudah)
            bab_sudah = True
            indent = 0.0
            continue
        m = re.match(r"^\*\*(\d+\.\d+(?:\.\d+)?\s+.*)\*\*$", s)
        if m:
            judul_sub(doc, m.group(1), 2)
            indent = 1.0
            continue
        m = re.match(r"^\*\*(Tabel\s+.*)\*\*$", s)
        if m:
            p = paragraf(doc, indent_kiri=indent, first_line=0, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.5)
            p.paragraph_format.space_before = Pt(6)
            r = p.add_run(m.group(1).replace("\\_", "_"))
            setel_run(r, ukuran=12, bold=True)
            continue
        # butir daftar README menjadi paragraf biasa
        if s.startswith("- "):
            s = s[2:]
        p = paragraf(doc, indent_kiri=indent, first_line=1.0)
        tambah_teks(p, s)
    return bab_sudah


def sampul(doc):
    for _ in range(3):
        sp = doc.add_paragraph()
        sp.paragraph_format.line_spacing = 1.5
    p = paragraf(doc, first_line=0, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run("DETEKSI AKTIVITAS DEFORESTASI HUTAN TROPIS MELALUI KLASIFIKASI MULTI-LABEL CITRA SATELIT BERBASIS DEEP LEARNING")
    setel_run(r, ukuran=14, bold=True)
    for _ in range(2):
        doc.add_paragraph()
    p = paragraf(doc, first_line=0, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run("LAPORAN PROYEK AKHIR")
    setel_run(r, ukuran=13, bold=True)
    p = paragraf(doc, first_line=0, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run("Mata Kuliah Praktisi Data Science (RPL24545)")
    setel_run(r, ukuran=12)
    for _ in range(3):
        doc.add_paragraph()
    p = paragraf(doc, first_line=0, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p.add_run("Disusun oleh Kelompok 10:")
    setel_run(r, ukuran=12)
    for nama in ("Riyan Zakaria Zulkarnain (244311058)", "Andrian Maulana (244311036)"):
        p = paragraf(doc, first_line=0, align=WD_ALIGN_PARAGRAPH.CENTER)
        r = p.add_run(nama)
        setel_run(r, ukuran=12)
    for _ in range(4):
        doc.add_paragraph()
    for teks in ("Program Studi Teknologi Rekayasa Perangkat Lunak", "Politeknik Negeri Madiun", "2026"):
        p = paragraf(doc, first_line=0, align=WD_ALIGN_PARAGRAPH.CENTER)
        r = p.add_run(teks)
        setel_run(r, ukuran=12, bold=True)


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, attr, Cm(2.5))
    sampul(doc)
    urutan = ["01-bab1.md", "02-bab2.md", "03-bab3.md", "04-bab45.md",
              "05-bab6a.md", "06-bab6b.md", "07-bab6c.md", "08-bab7.md", "09-pustaka.md"]
    bab_sudah = False
    for nama in urutan:
        bab_sudah = proses_berkas(doc, SRC / nama, bab_pertama=not bab_sudah) or bab_sudah
    tujuan = Path(__file__).resolve().parent.parent / "results" / "244311058_Riyan_Zakaria_Zulkarnain_Laporan_Akhir.docx"
    doc.save(tujuan)
    print("tersimpan:", tujuan)


if __name__ == "__main__":
    main()
