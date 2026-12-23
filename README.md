# HyPath-KG：融合混合启发式搜索与大模型语义引导的知识图谱多跳推理

**课程**：2026 秋《人工智能》选修课期末课程论文系统实现  
**作者**：蔡波（202425220201，数学与信息学院（软件学院），软件工程）  
**指导教师**：王美华 副教授  
**仓库**：<https://github.com/Bryce-border/HyPath>  
**演示视频**：`video/HyPath-KG_demo.mp4`（58 秒，含中文旁白；也可在仓库页面直接播放）

HyPath-KG 面向 MetaQA 电影知识图谱多跳问答，提出“关系骨架搜索 + 实体集合传播”的两层推理表示，将 **TF-IDF 词面先验、Qwen2.5-1.5B-Instruct 少样本目标关系先验、跳数/答案类型/往返结构先验** 统一到一个可解释打分函数中，并在其上运行 **A\* 启发式搜索、MCTS 探索与遗传算法重组**。系统进一步使用 **bge-small-en-v1.5 对比式检索证据** 与 **13 维特征的小样本 Logistic 置信校准**，在证据不足时拒答，从而抑制幻觉。

---

## 1. 主要结果（每跳 500 题；单位：%）

| 方法 | 1-hop | 2-hop | 3-hop | 平均 | 平均 SetF1 | 不可答集幻觉率 |
|---|---|---|---|---|---|---|
| Surface-Beam | 96.2 | 75.0 | 73.4 | 81.5 | 78.6 | — |
| LLM-Beam | 94.2 | 80.2 | 53.6 | 76.0 | 73.0 | — |
| MCTS | 96.6 | 82.4 | 76.0 | 85.0 | 79.9 | — |
| GA | 96.6 | 90.0 | 94.2 | 93.6 | 89.4 | — |
| A* | 96.6 | 90.0 | 94.6 | 93.7 | 89.7 | — |
| Hybrid w/o LLM | 95.2 | 75.2 | 73.8 | 81.4 | 78.4 | — |
| HyPath（search） | 96.6 | 90.0 | 94.6 | 93.7 | 89.7 | 88.4 |
| **HyPath w/o Calib.** | **99.6** | **90.0** | **94.6** | **94.7** | **90.7** | 88.4 |
| **HyPath（Full）** | 98.2 | 85.8 | 88.6 | 90.9 | 87.0 | **6.5** |

- 完整系统条件准确率（仅统计实际作答样本）：1-hop **100.0%**、2-hop **97.5%**、3-hop **94.5%**。
- 校准：ECE **0.212 → 0.067**，Brier **0.123 → 0.038**。
- 不可答集幻觉率：证据掩蔽 **76.8% → 1.6%**，类型冲突 **100.0% → 11.4%**（拒答阈值 τ=0.60）。
- 先验诊断（900 条校准问句）：LLM 目标关系 Top-1 **91.1% → 融合校正 97.0%**；跳数先验准确率 **98.9%**。
- 复现实验：`results/table_main.json`、`results/results_main.json`、`results/results_ablation.json`、`results/hallucination_summary.json`、`results/calibration_analysis.json` 与全部逐题预测 `results/predictions/`。

> 诚实说明：在 MetaQA 这样关系种类较少（9 类基础关系、18 个有向关系）的基准上，A* 单独已达到与混合搜索相同的 Top-1 覆盖率；MCTS/GA 的附加精度贡献有限，混合框架的价值主要在于组件互补、候选多样性与消融可验证性。论文第 4.2–4.3 节与第 5.2 节对此有完整讨论。

---

## 2. 目录结构

```
HyPath-KG/
├── hypath/                  # 核心算法库
│   ├── kg.py                # 知识图谱、双向邻接表、实体类型推断
│   ├── semantics.py         # 词面先验、LLM 目标关系先验、跳数/答案类型规则
│   ├── search.py            # QueryState、A*、MCTS、GA、混合搜索
│   ├── evidence.py          # bge-small 句向量对比证据（TF-IDF 回退）
│   ├── calibration.py       # 13 维特征、Logistic 校准、ECE、阈值
│   ├── pipeline.py          # 统一推理流水线、方法预设
│   └── metrics.py           # 指标、bootstrap、McNemar
├── scripts/
│   ├── prepare_data.py      # MetaQA 数据划分、不可答集构造
│   ├── split_3hop_calib.py  # 划出 300 条三跳校准样本
│   ├── precompute_priors.py # 用 Qwen2.5-1.5B 预计算 517 个模板先验
│   ├── fit_calibrator.py    # 拟合置信校准器与拒答阈值
│   ├── run_experiments.py   # 主实验 / 消融（多进程）
│   ├── eval_unanswerable.py # 不可答集幻觉评测
│   ├── run_sensitivity.py   # 超参数敏感性
│   ├── tune_weights.py      # 校准集权重网格搜索
│   ├── analyze_results.py   # 汇总表、ECE、显著性、阈值扫描
│   ├── make_figures.py      # 生成全部论文图
│   └── record_demo.py       # Playwright 录制 58 秒演示
├── server/
│   ├── app.py               # FastAPI 后端（/api/query、/api/status、/api/examples）
│   └── static/              # 原生 HTML/CSS/JS 前端（三栏推理工作台）
├── data/
│   ├── metaqa/              # kb、测试集、校准集、不可答集、llm_priors.json
│   ├── demo_examples.json
│   └── README.md            # 数据来源、划分与许可证说明
├── artifacts/calibrator.json
├── results/                 # CSV/JSON 结果、预测、论文图表
├── paper/                   # 论文 DOCX/PDF、构建脚本与章节源码
├── video/HyPath-KG_demo.mp4 # 演示视频（58 秒，含旁白）
├── docs/screenshots/        # 系统界面截图
├── tests/                   # pytest 单元测试（12 项）
├── README.md / LICENSE / requirements.txt
```

---

## 3. 快速开始

### 3.1 环境

实验环境：Windows 11，16 核 CPU，15.3 GB 内存，无 GPU；Python 3.12。安装依赖：

```bash
pip install -r requirements.txt
```

> 只跑推理与复现实验不需要下载大模型：`data/metaqa/llm_priors.json` 已包含 517 个模板的 LLM 先验，`artifacts/calibrator.json` 已包含校准参数。  
> 若需要在线计算新模板先验或启用自由文本查询的大模型先验，请下载模型到 `models/`：
> - `Qwen/Qwen2.5-1.5B-Instruct` → `models/Qwen2.5-1.5B-Instruct`
> - `BAAI/bge-small-en-v1.5` → `models/bge-small-en-v1.5`
>
> 本文实验中模型位于仓库外，可通过环境变量 `HYPATH_LLM_DIR`、`HYPATH_BGE_DIR` 指定绝对路径；未提供 BGE 时证据模块自动回退到 TF-IDF。

### 3.2 启动演示系统

```bash
# Windows PowerShell / Bash
export HYPATH_BGE_DIR=/path/to/bge-small-en-v1.5   # 可选
export HYPATH_ONLINE_LLM=0                          # 0=仅用缓存；1=后台懒加载 LLM
python -m uvicorn server.app:app --host 127.0.0.1 --port 8011
```

浏览器打开 <http://127.0.0.1:8011>。界面支持：

- 8 个内置示例：1/2/3-hop 可答样例 + 证据缺失 / 类型冲突不可答样例；
- 三种模式：**完整系统**（证据+校准+拒答）、**关闭证据**、**仅混合搜索**（无证据、无校准）；
- 点击候选骨架可切换查看该骨架的实体路径与可达答案；
- 实时显示路径链、答案集合、校准刻度（原始/校准/τ）、9 类目标关系先验与推理指标。

### 3.3 运行单元测试

```bash
python -m pytest -q tests/
# 12 passed
```

### 3.4 复现实验与图表

```bash
# 数据（已随仓库提供；从原始镜像重建时执行）
python scripts/prepare_data.py --raw_dir /path/to/raw_metaqa --out_dir data/metaqa
python scripts/split_3hop_calib.py

# 可选：重新计算 LLM 先验（需要 Qwen2.5-1.5B-Instruct）
python scripts/precompute_priors.py --model_dir models/Qwen2.5-1.5B-Instruct

# 拟合置信校准器（900 可答 + 900 掩蔽对照）
python scripts/fit_calibrator.py --bge_dir models/bge-small-en-v1.5

# 主实验 / 消融 / 不可答评测 / 敏感性
python scripts/run_experiments.py --methods surface_beam,llm_beam,astar,mcts,ga,hybrid_no_llm,hybrid,full --n_per_hop 500 --workers 10 --tag main
python scripts/run_experiments.py --methods full_no_calibration,full_no_evidence,full_no_astar,full_no_mcts,full_no_ga,full_no_llm --n_per_hop 500 --workers 10 --tag ablation
python scripts/eval_unanswerable.py --methods full,full_no_evidence,full_no_calibration,hybrid --workers 10 --tag main
python scripts/run_sensitivity.py --n_per_hop 150 --workers 10

# 汇总统计与图
python scripts/analyze_results.py
python scripts/make_figures.py
```

### 3.5 重新构建论文

```bash
python paper/build_paper.py --github https://github.com/Bryce-border/HyPath
```

脚本读取 `../2 期末课程论文模版.docx` 的封面与校徽，生成 `paper/HyPath-KG_论文.docx`；再用 Word 导出 `.doc` 与 `.pdf`（见 `paper/README.md`）。

---

## 4. 方法要点

1. **关系骨架 × 实体传播**：状态为长度 1–3 的有向关系元组，前沿集合按 `F_t = Step(F_{t-1}, r_t)` 精确传播；可行性与可达答案集由集合运算给出，避免实体级路径的组合爆炸。
2. **统一打分**：词面 TF-IDF 先验与 LLM 目标关系先验以相对均匀分布的对数似然比形式融合；LLM 仅负责 9 类“最终答案关系”分类（5 个少样本示例），并以共享线索 / 单家族规则校正；跳数由问句语言规则给出；答案类型、往返骨架与共享关系一致性提供结构约束。
3. **混合搜索**：A*（乐观语义上界，预算 64）→ MCTS（PUCT，40 次模拟）→ 遗传算法（24×5，锦标赛/单点交叉/变异/精英保留），共享 `QueryState` 遍历缓存并合并候选。
4. **对比式证据**：bge-small 编码问句与骨架证据句，计算绝对余弦相似度与相对最强竞争骨架的边距，`S' = S + 0.5×(3·margin + 0.5·sim)` 重排前 10 个候选。
5. **小样本校准与拒答**：13 维特征（分数、间隔、证据相似度/边距、跳数、答案数、熵、候选离散度、类型匹配等）+ L2 Logistic 回归（C=0.5），在 900 可答 + 900 掩蔽对照上拟合，阈值 τ=0.60。

---

## 5. 数据与可复现性说明

- MetaQA 知识库来自公开镜像（`Roy025/MetaQA-ML`，原始 `yuyuz/MetaQA`）。由于官方 Google Drive 不可达，镜像中缺少 1-hop/2-hop 官方测试文件，本文从官方 1/2-hop 训练划分按固定种子无放回抽取与原测试集等规模的问题作为测试集（9,947 / 14,872 条），并与校准集严格不交；3-hop 使用官方测试集去除 300 条校准样本后的 13,974 条。详见 `data/README.md` 与论文 2.3 节。
- 所有随机过程（数据抽样、MCTS/GA、bootstrap）使用固定种子；实验在 10 进程并行下执行，结果可重复。
- 不可答集为人工构造（证据掩蔽 / 主题类型冲突），论文 5.2 节讨论了其局限。

## 6. 引用与许可

- 代码：MIT License（见 `LICENSE`）。
- MetaQA 数据：Creative Commons License（见 `data/metaqa/LICENSE_MetaQA.txt`）。
- 若使用本工作，请引用：

```
蔡波, 王美华. 融合混合启发式搜索与大模型语义引导的知识图谱多跳推理方法[R].
华南农业大学 2026 秋《人工智能》选修课期末课程论文, 2026.
https://github.com/Bryce-border/HyPath
```
