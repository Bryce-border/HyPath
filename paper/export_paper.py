"""Export the built DOCX to PDF and legacy DOC with Microsoft Word COM."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TITLE = "融合混合启发式搜索与大模型语义引导的知识图谱多跳推理方法"
DEFAULT_BASE = ROOT.parent / f"202425220201_蔡波_{TITLE}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=str(ROOT / "paper" / "HyPath-KG_论文.docx"))
    ap.add_argument("--out_base", default=str(DEFAULT_BASE))
    args = ap.parse_args()
    src = Path(args.docx)
    if not src.exists():
        subprocess.check_call([sys.executable, str(ROOT / "paper" / "build_paper.py")])
    out_base = Path(args.out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT.parent / "_work"
    tmp_dir.mkdir(exist_ok=True)
    tmp_docx = tmp_dir / "paper_export_tmp.docx"
    tmp_pdf = tmp_dir / "paper_export_tmp.pdf"
    tmp_doc = tmp_dir / "paper_export_tmp.doc"
    shutil.copyfile(src, tmp_docx)
    for p in (tmp_pdf, tmp_doc):
        if p.exists():
            p.unlink()
    import win32com.client as win32
    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = word.Documents.Open(str(tmp_docx), ReadOnly=True)
    pages = doc.ComputeStatistics(2)
    doc.ExportAsFixedFormat(str(tmp_pdf), 17)
    doc.SaveAs2(str(tmp_doc), 0)
    doc.Close(False)
    word.Quit()
    shutil.copyfile(src, str(out_base) + ".docx")
    shutil.copyfile(tmp_pdf, str(out_base) + ".pdf")
    shutil.copyfile(tmp_doc, str(out_base) + ".doc")
    # copies kept inside the repository paper/ directory
    shutil.copyfile(tmp_pdf, ROOT / "paper" / "HyPath-KG_论文.pdf")
    print("pages:", pages)
    print("saved:", str(out_base) + ".docx / .doc / .pdf")


if __name__ == "__main__":
    main()
