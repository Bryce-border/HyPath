# 论文构建与导出

- `docx_helpers.py`：基于 `../2 期末课程论文模版.docx` 的封面与排版工具（保留校徽、封面字段与表格/图注/公式样式）。
- `sections_front.py` / `sections_method.py` / `sections_eval.py` / `sections_end.py`：摘要、正文六章、参考文献源码。
- `build_paper.py`：生成 `paper/HyPath-KG_论文.docx`。

```bash
python paper/build_paper.py --github https://github.com/Bryce-border/HyPath
python paper/export_paper.py
```

`export_paper.py` 调用本机 Microsoft Word 将 DOCX 导出为 `.doc`（Word 97-2003）与 `.pdf`，并复制到论文要求命名 `学号_姓名_论文名.doc/.pdf`。若没有安装 Word，可手动用 WPS/Word 另存为 `.doc` 并导出 PDF。

当前版本：中文正文约 1.96 万字，含 6 幅图、8 张表、6 个编号公式、30 条参考文献，导出共 38 页。
