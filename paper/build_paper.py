"""Build the course paper DOCX from the official template."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PAPER))

from docx_helpers import Paper
from sections_front import build_front, build_section1, build_section2
from sections_method import build_section3
from sections_eval import build_section4
from sections_end import REFERENCES, build_section5, build_section6

TEMPLATE = ROOT.parent / "2 期末课程论文模版.docx"
TITLE_SHORT = "融合混合启发式搜索与大模型语义引导的知识图谱多跳推理方法"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--github", default="https://github.com/your-id/HyPath-KG")
    ap.add_argument("--journal", default="无（按课程论文模板格式）")
    ap.add_argument("--out", default=str(ROOT / "paper" / "HyPath-KG_论文.docx"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pb = Paper(TEMPLATE, args.github, args.journal, (2026, 12, 23))
    build_front(pb)
    build_section1(pb)
    build_section2(pb)
    build_section3(pb)
    build_section4(pb)
    build_section5(pb)
    build_section6(pb)
    refs = list(REFERENCES) + [
        f"项目源代码、实验数据与 58 秒演示视频：{args.github}（仓库包含 hypath/、scripts/、server/、data/、results/、paper/ 与 video/HyPath-KG_demo.mp4）."
    ]
    pb.references(refs)
    pb.doc.save(str(out))
    cn, en, total = pb.word_count()
    print(f"saved {out}")
    print(f"chinese_chars={cn} english_words={en} figures={pb.figure_no} tables={pb.table_no} equations={pb.eq_no}")


if __name__ == "__main__":
    main()
