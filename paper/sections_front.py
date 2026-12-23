"""Front matter and Sections 1-2 of the course paper."""
from __future__ import annotations

from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH

FIG_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"


def build_front(pb):
    pb.title("融合混合启发式搜索与大模型语义引导的知识图谱多跳推理方法")
    pb.authors("蔡波，王美华（通讯作者，wangmeihua@scau.edu.cn）")
    pb.affiliation("（华南农业大学 数学与信息学院（软件学院），广东 广州 510642）")

    pb.abstract_cn(
        "知识图谱多跳问答要求从主题实体出发，在包含数万实体与数十万三元组的关系图上定位一条能够回答自然语言问题的推理路径，并保证答案有据可查。现有方法或依赖稠密嵌入与端到端训练，路径可解释性较弱；或直接让大模型生成答案，容易在证据不足时产生幻觉；而单纯堆叠搜索算法又难以同时刻画关系方向、跳数与共享关系等细粒度语义。针对上述问题，本文设计并实现了 HyPath-KG 系统，提出一种融合 A* 启发式搜索、蒙特卡洛树搜索（MCTS）、遗传算法与大模型语义引导的混合多跳推理框架。该方法首先将推理路径抽象为 18 个有向关系组成的“关系骨架”，并用实体集合传播精确计算每条骨架的可达答案集；随后融合 TF-IDF 词面先验与 Qwen2.5-1.5B-Instruct 少样本 9 类目标关系先验，并引入由问句共享线索、嵌套结构与答案实体类型推导的跳数和结构约束，构建统一路径打分函数。A* 以乐观语义上界作为启发式优先扩展，MCTS 以 UCT 探索备选骨架，遗传算法通过交叉、变异与精英保留重组候选，三者共享遍历缓存并合并候选。为抑制幻觉，本文进一步采用 bge-small-en-v1.5 句向量对候选路径进行对比式检索证据打分，并以 13 维特征在 900 条分层校准样本和 900 条掩蔽对照样本上拟合 Logistic 置信校准器，在阈值 τ=0.60 下对证据不足的问题拒答。在 MetaQA 的 1/2/3-hop 共 38,793 条测试问题与 1,800 条不可答样本上的实验表明：HyPath-KG 不启用校准时平均答案集覆盖率达到 94.7%，较词面束搜索、LLM 束搜索与 MCTS 分别提升 13.2、18.7 与 9.7 个百分点，且配对检验均达到 p<0.001 的显著水平；完整系统在保持 90.9% 平均覆盖率与 94.5%～100% 条件准确率的同时，将期望校准误差从 0.212 降至 0.067，在证据掩蔽不可答集上的幻觉率由 76.8% 降至 1.6%，在类型冲突不可答集上由 100% 降至 11.4%。系统代码、实验脚本与演示视频已随文给出。"
    )
    pb.keywords_cn(
        "知识图谱多跳推理；混合启发式搜索；A*算法；蒙特卡洛树搜索；遗传算法；大模型语义引导；置信校准；幻觉抑制"
    )
    pb.clc("中图分类号：TP391.1　　文献标志码：A")

    pb.english_title(
        "HyPath-KG: Hybrid Heuristic Search and LLM Semantic Guidance for Multi-hop Reasoning over Knowledge Graphs"
    )
    pb.english_meta("Bo Cai, Meihua Wang* (*Corresponding author, wangmeihua@scau.edu.cn)")
    pb.english_meta("(College of Mathematics and Informatics (College of Software), South China Agricultural University, Guangzhou 510642, China)", size=9)
    pb.english_abstract(
        "Multi-hop question answering over knowledge graphs (KGQA) requires locating an evidence path from a topic entity to the answer in a noisy and sparse relational graph. Existing solutions either rely on dense embeddings and end-to-end training with limited interpretability, or prompt large language models (LLMs) to answer directly and suffer from hallucination when evidence is insufficient. This paper presents HyPath-KG, a hybrid multi-hop reasoning framework that combines A* heuristic search, Monte Carlo tree search (MCTS), a genetic algorithm (GA) and LLM-based semantic guidance. The reasoning process is abstracted into relation-skeleton search with exact entity-set propagation. A unified scoring function fuses a TF-IDF surface prior, a few-shot nine-class target-relation prior produced by Qwen2.5-1.5B-Instruct, a linguistic hop prior, an answer-type constraint and round-trip/shared-relation structural constraints. A*, MCTS and GA share a traversal cache and produce complementary candidates. For hallucination suppression, a contrastive retrieval evidence scorer based on bge-small-en-v1.5 reranks the candidates, and a 13-feature logistic calibrator fitted on 900 stratified calibration questions and 900 masked controls abstains when the calibrated confidence is below τ = 0.60. Experiments on 38,793 MetaQA questions (1/2/3-hop) and 1,800 unanswerable questions show that HyPath-KG achieves 94.7% average answer-set coverage without calibration, outperforming surface beam search, LLM beam search and MCTS by 13.2, 18.7 and 9.7 percentage points, respectively. The full system retains 90.9% average coverage with 94.5%-100% selective accuracy, reduces expected calibration error from 0.212 to 0.067, and lowers the hallucination rate from 76.8% to 1.6% on evidence-masked unanswerable questions (from 100% to 11.4% on type-mismatch questions). Code, scripts and a demonstration video are publicly available."
    )
    pb.english_meta("Key words: knowledge graph multi-hop reasoning; hybrid heuristic search; A* algorithm; Monte Carlo tree search; genetic algorithm; LLM semantic guidance; confidence calibration; hallucination suppression", size=9.5, before=0, after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)


def build_section1(pb):
    pb.h1("一、背景与目标")
    pb.h2("1.1 研究背景与问题")
    pb.p(
        "知识图谱（Knowledge Graph, KG）以“头实体—关系—尾实体”的三元组形式组织事实，能够为问答系统提供结构化、可追溯的知识来源。与单跳查询不同，现实中的问题往往需要沿多条关系边连续推理：例如“与《猫鼠游戏》共享导演的电影使用了哪些语言”需要先从电影找到导演，再从导演回到其执导的其他电影，最后读取这些电影的语言属性。这类多跳问答（Multi-hop Knowledge Graph Question Answering）要求在包含数万实体、十余万三元组的关系图上，自动寻找一条从主题实体通往答案实体的路径，并把路径上的实体集合作为答案返回[1-3]。由于答案的正确性直接依赖路径是否正确，多跳推理既是知识图谱问答的核心挑战，也是检验符号搜索与大模型推理能否协同工作的重要测试场景。"
    )
    pb.p(
        "近年来，围绕知识图谱多跳问答形成了三类技术路线。第一类基于语义解析或查询图生成，将自然语言映射为逻辑形式后再在图上执行[4,5]；第二类将实体与关系编码到连续向量空间，通过嵌入模型或图神经网络完成链接预测与路径补全[1,7,10]；第三类使用强化学习或迭代检索在图上逐步扩展路径[6,8,9]。这些方法在标准数据集上取得了良好效果，但通常依赖大规模标注数据进行端到端训练，路径搜索过程被隐式地压缩在参数中，难以逐跳解释“为什么选择这条关系”“为什么停在两跳而不是三跳”。与此同时，大语言模型（Large Language Model, LLM）凭借上下文学习与指令遵循能力，为知识密集型问答提供了新的范式：检索增强生成（Retrieval-Augmented Generation, RAG）把外部证据拼接到提示词中[11,12]，思维链、ReAct 与思维树等方法则以自然语言组织中间推理步骤[13-15]。然而，大模型的知识边界与事实性仍不可靠，当检索上下文缺失或相互冲突时，模型往往倾向于给出流畅但缺乏证据的答案，即产生幻觉[17,18]。"
    )
    pb.p(
        "把上述两条线索放在一起可以发现，多跳知识图谱问答的难点并不只是“模型够不够大”，而是三个相互耦合的问题。其一是搜索空间问题：图中的实体度数分布高度不均，演员、导演等节点的邻接边可达数十条，若直接从主题实体逐边枚举三跳路径，候选数量会迅速膨胀；同时同一关系存在正向与反向两种方向语义，模型必须同时判断关系类型、方向与跳数。其二是语义对齐问题：问句使用“执导”“编剧”“共享”“上映年份”等自然语言表达，而知识图谱使用 directed_by、written_by、release_year 等规范化关系名，且同一个词在不同句法位置可能对应不同的中间关系或目标关系。小规模大模型在逐步选择关系时容易受到选项顺序与末关系词干扰，出现“把最终答案关系误填到中间步骤”的系统性偏差。其三是可信输出问题：即便搜索得到了候选路径，系统也需要判断证据是否足以支撑结论；在证据被遮蔽、主题实体类型与问题前提冲突等不可答场景下，“强行给出一个最可能的实体”与“承认无法回答”具有截然不同的应用风险。"
    )
    pb.p(
        "基于上述观察，本文不采用端到端训练路线，而是把知识图谱多跳问答拆成可检查的组件：用关系骨架压缩搜索空间，用实体集合传播保证路径可行性，用大模型提供目标关系语义先验，用经典启发式搜索与进化算法完成路径探索，再用对比式证据与小样本置信校准决定“回答还是拒答”。这一设计使每一步决策都有明确的分数与证据来源，也便于在 CPU 环境下复现和部署。"
    )

    pb.h2("1.2 研究目标")
    pb.p(
        "本文的总体目标是：面向 MetaQA 电影知识图谱多跳问答任务，实现一个无需大规模端到端训练、可解释、可复现且能够拒答的混合推理系统，并在统一评测协议下验证各组件的作用与边界。围绕总体目标，本文设定以下四个具体目标。"
    )
    pb.p(
        "（1）构建统一的关系骨架搜索表示。将一条 k 跳推理路径拆成由 k 个有向关系组成的关系骨架序列，并以实体集合传播计算每一跳的可达实体前沿；使 A*、MCTS 与遗传算法能够在同一状态表示、同一打分函数与同一遍历缓存上工作，从而支持对三种搜索策略的公平比较与候选合并。"
    )
    pb.p(
        "（2）设计语义与结构相融合的路径打分函数。在词面 TF-IDF 先验之外，引入基于 Qwen2.5-1.5B-Instruct 少样本提示的目标关系先验，并以共享关系线索、嵌套结构和答案类型规则对先验进行校正；同时引入跳数先验、答案实体类型约束以及往返/共享骨架一致性约束，使打分函数能够同时区分“哪条关系”和“第几步使用哪条关系”。"
    )
    pb.p(
        "（3）实现证据驱动的幻觉抑制与置信校准。使用句向量模型对候选路径构造对比式检索证据，输出绝对相似度与相对最强负证据的边距；在此基础上提取 13 维查询级特征，在少量校准样本上拟合 Logistic 校准器并学习拒答阈值，使系统在证据充分时给出答案、在证据不足或类型冲突时选择拒答。"
    )
    pb.p(
        "（4）完成可运行系统与可复现实验。实现 FastAPI 后端与浏览器前端组成的交互式推理控制台，支持一跳、三跳、不可答样例演示以及“完整系统 / 关闭证据 / 仅混合搜索”三种模式对比；把数据划分、LLM 先验预计算、实验脚本、校准器、图表与演示视频一并整理为开源仓库，保证结果可由脚本重新生成。"
    )

    pb.h2("1.3 主要工作与贡献")
    pb.p(
        "本文的主要工作与贡献可以概括为以下四个方面。第一，提出 HyPath-KG 混合多跳推理框架，将关系骨架抽象、实体集合传播、A* 启发式搜索、MCTS 探索与遗传算法重组统一在一个可解释的打分空间中。与把大模型直接当作答案生成器不同，本文让大模型只负责它擅长的“目标关系语义判断”，把路径的精确可达性交给知识图谱上的集合传播，从而兼顾语义灵活性与符号准确性。"
    )
    pb.p(
        "第二，提出语义—结构双通道先验。语义通道通过少样本 9 类目标关系分类获得大模型先验，并利用共享关系词（share、same、also、co- 等）与嵌套结构规则对其进行校正，使目标关系 Top-1 准确率从 91.1% 提升至 97.0%；结构通道根据问句语言线索推导跳数先验（在 900 条校准问句上准确率 98.9%），并结合答案实体类型与往返骨架一致性约束，显著缓解了“短路径偏好”与“自环骨架”问题。消融实验表明，去除大模型先验后混合搜索的平均覆盖率由 93.7% 降至 81.4%，其中三跳覆盖率下降 20.8 个百分点。"
    )
    pb.p(
        "第三，提出对比式检索证据与小样本置信校准相结合的拒答机制。本文以 bge-small-en-v1.5 计算候选骨架与问句的语义相似度及相对最强竞争骨架的对比边距，并以 900 条分层校准样本与 900 条掩蔽对照训练 13 维 Logistic 校准器。完整系统将期望校准误差从 0.212 降至 0.067，在证据掩蔽不可答集与类型冲突不可答集上分别把幻觉率降至 1.6% 与 11.4%，同时保持 90.9% 的平均答案覆盖率与 94.5%～100% 的条件准确率。风险—覆盖曲线进一步展示了阈值 τ 对“多作答”和“多拒答”的调节作用。"
    )
    pb.p(
        "第四，完成了一个可运行、可演示、可复现的系统。后端提供状态查询、样例获取与推理接口，前端以“推理路径图 + 候选骨架 + 校准刻度 + 目标关系先验”的形式展示每个决策依据；全部实验在 16 核 CPU、无 GPU 的环境下完成，LLM 先验按 517 个去实体化模板缓存，在线推理不重复调用大模型。相关代码、实验脚本与 58 秒演示视频见文末链接。"
    )

    pb.h2("1.4 论文组织结构")
    pb.p(
        "本文余下部分安排如下：第二章介绍知识图谱多跳问答、路径搜索、大模型语义引导与幻觉抑制的相关工作，并说明实验数据、划分方式与开发环境；第三章详细给出 HyPath-KG 的总体框架、统一打分函数、A*/MCTS/遗传算法设计、证据模块、校准与系统实现；第四章报告主实验、消融实验、幻觉抑制、校准分析、效率与超参数敏感性结果，并给出典型案例；第五章总结实践过程中遇到的问题、解决办法、不足与改进方向；第六章给出结论。"
    )


def build_section2(pb):
    pb.h1("二、相关技术与工具准备")
    pb.h2("2.1 知识图谱多跳问答与路径搜索")
    pb.p(
        "知识图谱问答早期以语义解析为主。Berant 等人[4]从问句—答案对中学习逻辑形式，Yih 等人[5]则通过分阶段查询图生成把问句逐步映射为可执行的查询图，这类方法可解释性强，但对语义解析器的鲁棒性要求较高，且难以处理表达多样、跳数不固定的问句。随着表示学习的发展，VRN[1]把知识图谱视为带有潜在离散推理路径的因子图，在 MetaQA 上验证了多跳推理的可行性；EmbedKGQA[7]与 Guu 等人[10]在嵌入空间完成实体与关系打分，降低了对路径标注的依赖，但难以直接给出显式路径。强化学习路线将推理视为序列决策：DeepPath[9]与 MINERVA[8]让智能体在图上逐步选择关系与实体，以奖励驱动路径搜索，PullNet[6]则把检索过程迭代地扩展到文本与图结构。上述工作为多跳推理奠定了方法基础，但在“显式路径搜索 + 大模型先验 + 可信拒答”的统一框架下仍缺少系统研究。"
    )
    pb.p(
        "在经典搜索与优化算法方面，A* 算法[19]以代价估计 g 与启发式估计 h 之和指导最优优先扩展，在路径规划与状态空间搜索中被广泛使用；蒙特卡洛树搜索[20,21]通过选择、扩展、模拟与回传四个步骤，用 UCT 公式在利用与探索之间取得平衡，尤其适合分支因子较大的树搜索；遗传算法[22,23]则把候选解编码为染色体，通过选择、交叉、变异与精英保留在离散组合空间中搜索。三者的共同特点是只依赖候选解的评价函数，不要求目标函数可微。将三者用于关系骨架搜索时，可以自然共享同一套实体集合传播与路径打分逻辑；但若启发式或适应度函数设计不当，三者也可能同时被错误的先验误导，因此，如何构造既符合知识图谱结构又能吸收大模型语义的打分函数，是混合搜索能否成立的关键。"
    )
    pb.p(
        "本文选择 MetaQA[1]作为主要评测数据。MetaQA 由 WikiMovies 电影知识图谱与模板化多跳问题组成，知识库包含 9 种基础关系、43,234 个实体与 134,741 条三元组；问题分为 1-hop、2-hop、3-hop 三个难度，每条问题标注了主题实体、答案集合与关系路径。由于关系类型有限、路径模式清晰，MetaQA 非常适合检验路径搜索与先验建模的有效性，也便于在 CPU 上完成可复现实验；其局限在于关系种类较少、问句模板化程度较高，结论向开放域知识图谱的外推需要谨慎，本文将在第五章讨论这一点。"
    )

    pb.h2("2.2 大模型语义引导、检索增强与幻觉抑制")
    pb.p(
        "大模型为知识密集型任务提供了新的推理接口。思维链提示[13]通过显式生成中间步骤提升多步推理能力，ReAct[14]把推理轨迹与工具动作交替组织，思维树[15]进一步把线性推理扩展为树搜索；Graph RAG[16]则尝试把图谱结构引入检索增强生成。与这些工作相比，本文的定位更“克制”：不要求 1.5B 级小模型生成完整答案或完整推理链，而是让它只输出 9 类目标关系的概率分布，把顺序与组合交给搜索算法，从而降低小模型在长链生成中的错误累积。"
    )
    pb.p(
        "检索增强生成[11,12]通过在生成前检索外部证据来缓解知识过时与事实错误，但检索结果本身可能不完整或与问题不匹配。在知识图谱场景中，候选路径本身就是结构化证据，如何判断“检索到的路径是否足够支持作答”是一个比“检索到更多路径”更关键的问题。已有研究表明，大模型幻觉可表现为事实性错误、无依据生成与指令偏离等多种形态[17,18]；置信校准[26,27]则试图让模型输出的置信度与实际正确率一致，其中 Platt 缩放与温度缩放是常用的后处理手段。本文借鉴这一思想，把路径搜索分数、证据对比边距、跳数、答案数量等特征送入 Logistic 校准器，并使用期望校准误差（Expected Calibration Error, ECE）与 Brier 分数评估校准效果。与仅做温度缩放的方法相比，本文的校准器同时利用语义证据与结构特征，输出的是“本次答案整体是否正确”的概率，因此可以直接用于拒答决策。"
    )
    pb.p(
        "句向量模型为路径证据比较提供了轻量工具。Reimers 与 Gurevych 提出的 Sentence-BERT[24]通过孪生网络把句子映射到稠密向量空间，bge-small-en-v1.5 是同类模型中体积较小、在 CPU 上推理较快的代表。本文把每条关系骨架转写为自然语言证据描述，用余弦相似度衡量问句与证据的匹配程度，并以“正证据分数减去最强竞争骨架分数”的对比边距作为证据充分性的一个信号。需要说明的是，句向量相似度只作为辅助特征，并不单独决定答案；最终的拒答由在标注校准集上拟合的校准器与阈值共同决定。"
    )

    pb.h2("2.3 数据集、划分与预处理")
    pb.p(
        "MetaQA 知识库共有 9 种基础关系：directed_by、written_by、starred_actors、release_year、in_language、has_tags、has_genre、has_imdb_votes 与 has_imdb_rating，共 134,741 条三元组、43,234 个实体。预处理时为每条三元组同时建立正向与反向邻接表，因此模型实际面对 18 个有向关系（如 directed_by 与 directed_by_reverse），每个实体节点还会缓存其可用关系列表以加速可行性判断。问句中的主题实体用方括号标出，例如“who was the director of [United 93]”；评测时把方括号内容替换为 <E> 得到去实体化模板，同一模板下的问题共享大模型先验，从而把在线 LLM 调用转化为 517 个模板的离线缓存。实体类型由三元组中的角色统计推断，分为 movie、person、year、language、genre、tag、rating 与 votes 八类，用于答案类型约束与类型冲突不可答集的构造。"
    )
    pb.p(
        "需要特别说明数据划分的细节与原因。MetaQA 官方发布页面提供的完整数据压缩包在本文实验环境中无法稳定下载，本文使用公开镜像中可获取的知识库、1-hop 与 2-hop 官方训练划分以及 3-hop 官方测试划分。由于镜像中缺少 1-hop 与 2-hop 的官方测试文件，本文从对应官方训练划分中按固定随机种子无放回抽取与官方测试集等规模的问题作为测试集（1-hop 9,947 条、2-hop 14,872 条），并保证其与校准集严格不交；3-hop 使用官方测试集，但从中划出 300 条作为三跳校准样本，其余 13,974 条用于测试。本文方法是免训练的（仅校准器使用少量标注样本），因此从训练划分中抽样评测不会造成任务训练泄漏；所有对比方法均在同一测试划分与同一随机种子上评测。表1给出了各数据集的规模与统计特征。"
    )
    pb.table(
        "实验数据集与划分统计",
        ["数据集合", "问句数", "模板数", "关系路径数", "多答案比例", "平均答案数", "用途"],
        [
            ["MetaQA 1-hop 测试", "9,947", "157", "13", "32.8%", "1.93", "主实验 / 消融"],
            ["MetaQA 2-hop 测试", "14,872", "210", "21", "60.2%", "6.21", "主实验 / 消融"],
            ["MetaQA 3-hop 测试", "13,974", "150", "15", "84.2%", "13.39", "主实验 / 消融"],
            ["分层校准集", "900", "—", "—", "—", "—", "置信校准 / 阈值"],
            ["不可答集（掩蔽）", "900", "—", "—", "—", "—", "幻觉评测"],
            ["不可答集（类型冲突）", "900", "—", "—", "—", "—", "幻觉评测"],
        ],
        font_size=8.8,
        col_widths=[3.1, 1.6, 1.5, 2.1, 2.0, 1.8, 2.6],
        note="注：主实验与消融实验在每跳 500 条测试问题上评测（共 1,500 条），不可答集每类每跳 300 条；三跳测试集已剔除 300 条校准样本。",
    )
    pb.p(
        "为了评估系统在“不应作答”场景下的行为，本文构造了两类不可答评测集。第一类是证据掩蔽型：对测试问句，在查询时屏蔽主题实体沿标准路径第一步的所有关系边，使原有推理链在知识图谱中不再可达，正确答案应为拒答；该设置模拟知识图谱不完整或关键事实缺失的情况。第二类是类型冲突型：保持问句句式不变，但把主题实体替换为与问题前提明显冲突的实体（例如把询问演员搭档问题中的主题替换为语言、年份或标签实体），并过滤掉替换后标准路径仍可达的样本，确保问题在语义上不可答。两类集合各 900 条，每跳 300 条。"
    )

    pb.h2("2.4 开发环境与工具链")
    pb.p(
        "全部实验在一台 16 核 AMD64 CPU、15.3 GB 内存、无 GPU 的 Windows 工作站上完成。Python 版本为 3.12，深度学习与模型推理使用 PyTorch 2.16.0（CPU）与 Transformers 4.46.3[29]；大模型语义先验使用 Qwen2.5-1.5B-Instruct[25]，以 float32 精度在 CPU 上推理；句向量证据模型使用 bge-small-en-v1.5[24]；置信校准器使用 scikit-learn 1.4.2[28] 的 LogisticRegression 实现；系统后端使用 FastAPI 0.141 与 Uvicorn 0.52，前端使用原生 HTML、CSS 与 JavaScript，演示视频由 Playwright 驱动 Edge 无头浏览器录制，并使用 FFmpeg 合成中文旁白。"
    )
    pb.p(
        "在工程实现上，LLM 先验按去实体化模板缓存：517 个唯一模板的批量推理耗时约 18.5 分钟，结果保存为 JSON 文件；在线推理只需读取缓存，不再加载 1.5B 模型，因此单题响应不受大模型推理速度限制。若遇到缓存之外的新问句，系统会回退到 TF-IDF 词面先验，或在后台懒加载在线模型后重新计算。项目代码按功能分为 hypath（知识图谱、语义先验、搜索、证据、校准、流水线）、scripts（数据准备、先验预计算、校准拟合、实验与绘图）、server（FastAPI 后端与静态前端）和 tests（单元测试）四个目录，并提供一键运行脚本与完整依赖清单。"
    )
