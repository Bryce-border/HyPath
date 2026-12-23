"""Sections 5-6 and references."""
from __future__ import annotations


def build_section5(pb):
    pb.h1("五、问题与改进思路")
    pb.h2("5.1 实践中遇到的核心问题及解决办法")
    pb.p(
        "**（1）数据获取与评测划分问题。** 实验初期尝试从 MetaQA 官方页面下载完整数据时，发现 Google Drive 链接在当前网络环境下无法访问，公开镜像仓库又只提供知识库、1/2-hop 训练划分与 3-hop 测试划分，缺少 1/2-hop 官方测试文件。为保证实验可复现且不引入泄漏，本文从 1/2-hop 官方训练划分中按固定种子无放回抽取与原测试集等规模的问题，并把校准样本从剩余部分单独划出；三跳测试集则先划出 300 条校准样本，再以剩余 13,974 条作为测试集。该处理虽然使 1/2-hop 的评测分布与官方测试集并非逐条相同，但三套划分共享同一知识图谱与模板分布，且校准集与测试集严格不交，所有方法在同一划分上比较，结论仍具有内部有效性。后续若获得官方完整测试文件，只需替换数据目录并重新运行脚本即可复现全部结果。"
    )
    pb.p(
        "**（2）小模型语义先验的偏差与改写。** 最初的设计是让大模型在每一步从 18 个有向关系中选择下一个关系。实验发现两个严重问题：0.5B 模型几乎总是选择选项列表中的第一个字母，存在强烈的位置偏置；1.5B 模型虽然能识别“导演”“语言”等词，但会被问句末尾的答案词吸引，把目标关系错误地填到中间步骤，且直接询问跳数时准确率只有约 40%～53%。针对这一现象，本文把任务从“逐步规划”改为“目标关系分类”：只要求模型判断最后一步使用 9 类基础关系中的哪一类，并用 5 个少样本示例与共享关系线索校正；同时把跳数推断交给可解释的语言规则。改写后目标关系 Top-1 准确率达到 97.0%，跳数规则准确率达到 98.9%，且 517 个模板可离线缓存。这一过程说明，小模型并非不能用，而是需要把任务设计到它真正擅长的粒度上。"
    )
    pb.p(
        "**（3）自环骨架与短路径偏好的修正。** 早期实现把大模型目标关系先验同时加到每一步的分数上，结果三跳问题中模型频繁选择 release_year → release_year_reverse → release_year 这类自环骨架：它在图上可行、目标关系也正确，但语义上只是“电影→年份→电影→年份”的重复往返；在 80 条抽样上，三跳覆盖率最初只有约 40%。本文随后做了三项修正：第一，目标关系先验只作用于路径最后一步，中间步骤由词面先验负责；第二，引入基于共享/嵌套线索的跳数先验；第三，加入往返骨架、共享关系一致性以及答案类型约束。修正后三跳无校准覆盖率提升至 94.6%，提升幅度超过 50 个百分点。调试过程中还出现过类型枢轴设置不当导致两跳覆盖率降为 0 的情况，最终通过把类型项改为以 0.45 为枢轴的线性奖励得到稳定结果。"
    )
    pb.p(
        "**（4）校准器跨跳外推与过度拒答。** 第一版校准器只在 600 条 1/2-hop 校准样本上训练，没有三跳样本。将其直接用于完整系统时，三跳问题被大量拒答：在 100 条三跳抽样上误拒率达 38%，覆盖率由 94% 降至 56%。原因是校准器把“跳数”学成了强负向特征，而三跳特征分布超出了训练范围。解决办法是从官方三跳测试集中划出 300 条加入校准集，共 900 条可答样本与 900 条掩蔽对照，并把 Logistic 回归的正则化系数从 1.0 调整为 0.5，最终三跳测试拒答率降至 6.2%，总体 ECE 由 0.212 降至 0.067。这一经历说明，校准器与搜索模型一样需要覆盖目标分布，小样本校准的“样本设计”比“模型复杂度”更重要。"
    )
    pb.p(
        "**（5）证据模块的时延与缓存策略。** 最初每次查询都对全部候选骨架重新调用 bge-small 编码，单题时延超过 1.5 秒。分析后发现，句向量编码的成本主要来自重复的“模板—骨架”文本对；由于关系骨架的种类有限，本文在 EvidenceScorer 内部按骨架元组缓存向量、按问句模板缓存查询向量，并对重排候选数限制为前 10 个。缓存命中后，批处理环境下的平均时延降至约 700 ms，且不影响覆盖率。与此同时，浏览器端在切换推理模式时需要根据当前模式重新设置阈值显示，早期版本在“仅混合搜索”模式下仍显示校准阈值，造成面板显示“拒答”而答案区显示“作答”的不一致；该问题已在前端逻辑中通过返回 calibration_enabled 字段与空阈值处理修正。"
    )
    pb.p(
        "**（6）类型冲突样本的残留误作答。** 在类型冲突不可答集上，完整系统虽然总体将幻觉率从 100% 降至 11.4%，但两跳子集仍有 30.3% 的样本被作答。进一步分析发现，这些样本的主题实体被替换为标签、年份或评分后，图谱中仍常存在“标签→电影→导演”“年份→电影→演员”等两步合法路径，且答案端类型与问题期望一致，导致打分与证据都难以区分。本文尝试过在路径分数中加入共享关系一致性惩罚，使总体幻觉率有所下降，但仍无法根治。更根本的解决办法是在路径搜索前显式校验主题实体类型与问题预设角色是否一致，或训练一个轻量的前提一致性分类器；这一方向已列入后续工作。"
    )

    pb.h2("5.2 存在的不足与局限性")
    pb.p(
        "第一，评测数据存在局限。MetaQA 仅有 9 种基础关系与 18 个有向关系，问句高度模板化，答案实体多为图谱中的直接邻居或两跳邻居；本文方法在该数据上取得的较高覆盖率，不能直接外推到关系数以千计、问句表达自由的开放域知识图谱（如 WebQSP、ComplexWebQuestions 或 Freebase 全图）。此外，受数据获取限制，1/2-hop 测试集由官方训练划分抽样得到，与官方测试集并非逐条相同；三跳测试集也剔除了 300 条校准样本，虽然划分规则透明，但与已发表结果进行数值对比时需要谨慎。"
    )
    pb.p(
        "第二，不可答评测集是人工构造的。证据掩蔽与类型替换能够模拟知识缺失和前提冲突，但与真实用户在知识图谱不完整时的提问分布仍有差距；部分掩蔽样本可能仍存在其他合理答案路径，部分类型替换样本的语法也不够自然。因此，表5中的幻觉率应理解为“在本文构造条件下的相对指标”，而非绝对风险。同时，本文没有开展人工评估，无法衡量生成解释的自然度与用户信任度。"
    )
    pb.p(
        "第三，方法本身仍有改进空间。大模型仅使用 1.5B 参数并将职责限制在目标关系分类，虽然降低了成本，但也限制了其对复杂嵌套语义的处理能力；证据模块使用通用句向量模型，缺少面向路径结构的交叉编码器重排；校准器在 2-hop 上反而使 ECE 从 0.062 升至 0.120，说明统一映射难以完全适配三个跳数；混合搜索中的 MCTS 与 GA 在当前数据上未带来显著精度增益，却使平均时延增至 A* 的约 7 倍；两跳类型冲突样本的 30.3% 误作答也说明前提一致性校验仍不充分。此外，系统仅完成了单机 CPU 演示与离线批量评测，尚未进行高并发压力测试、权限控制与日志审计，距离生产部署仍有工程差距。"
    )

    pb.h2("5.3 后续改进方向")
    pb.p(
        "针对上述不足，后续工作可从数据、方法、证据与系统四个层面展开。数据层面，计划在 WebQSP、ComplexWebQuestions 与 KQA Pro 等更大规模、多关系类型的数据集上验证方法，并补充人工构造的不可答与对抗样本，建立更贴近真实使用场景的评测协议；对于低资源语言场景，可探索把中文/英文问句与目标语言实体描述对齐，构建跨语言检索增强的多跳推理流程。方法层面，可尝试让 1.5B 模型同时输出目标关系、期望答案类型与跳数的联合分布，或使用 LoRA 等参数高效微调方式在小规模合成数据上增强其结构感知能力；搜索方面，可引入基于类型约束的实体级剪枝与动态预算分配，在歧义较高的问题上才启用 MCTS/GA，从而降低平均时延。"
    )
    pb.p(
        "证据与校准层面，可使用交叉编码器对“问句—路径文本”进行细粒度打分，引入反事实负采样与路径级自然语言推理，提升对“图上可达但语义不可答”样本的识别能力；校准方面，可尝试按跳数分层校准、保序回归或共形预测，在给定风险水平下提供带统计保证的拒答阈值。系统层面，可将句向量与 LLM 先验进一步缓存与批处理化，增加流式输出、查询日志与人工反馈接口，并在容器化环境中完成并发与稳定性测试。"
    )

    pb.h2("5.4 实践收获")
    pb.p(
        "本次课程实践的最大收获是理解了一个完整的智能系统如何从“想法”走到“可验证的结论”。在最初阶段，注意力集中在堆叠更多模块（A*、MCTS、GA、LLM 先验），但真正推动性能提升的并不是模块数量，而是对错误案例的逐条分析：正是通过观察自环骨架、短路径偏好、校准器跨跳外推与类型冲突样本，才逐步明确了“目标关系只作用于末步”“跳数先验要从语言结构来”“校准集必须覆盖三跳”等关键设计。消融实验也提醒我，MCTS 与 GA 在当前数据上并未带来显著增益，诚实地报告负结果比夸大混合框架的作用更有价值。"
    )
    pb.p(
        "其次，本文体会到可复现工程的重要性。把数据划分、LLM 先验缓存、校准器参数、实验脚本与绘图脚本全部脚本化之后，每次修改打分函数或权重都可以在几分钟内重新生成全部表格与图片，从而支持快速迭代与错误定位；单元测试则帮助我在重构搜索与校准接口时及时发现字段缺失与边界错误。最后，系统演示环节让我意识到“可解释”不仅是论文里的一个词：当路径链、候选列表、证据边距与置信刻度同时呈现在界面上时，用户能够直观看到系统为什么作答、为什么拒答，这比单纯给出一个答案更有说服力。"
    )


def build_section6(pb):
    pb.h1("六、结论")
    pb.p(
        "本文面向知识图谱多跳问答任务，设计并实现了融合混合启发式搜索与大模型语义引导的 HyPath-KG 系统。方法上，本文将推理过程抽象为关系骨架搜索与实体集合传播两层，构建了融合词面先验、大模型目标关系先验、跳数先验、答案类型约束与往返结构一致性的统一打分函数；在搜索层，A* 以乐观语义上界优先扩展，MCTS 以 UCT 探索备选路径，遗传算法通过交叉与变异重组候选，三者共享遍历缓存并合并结果；在可信输出层，本文使用句向量对比证据与 13 维特征的小样本 Logistic 校准器，在阈值 τ=0.60 下实现选择性作答与拒答。"
    )
    pb.p(
        "在 MetaQA 1/2/3-hop 共 38,793 条测试问题与 1,800 条不可答样本上的实验表明：不使用校准时，HyPath-KG 的平均答案集覆盖率达到 94.7%，较词面束搜索、LLM 束搜索与 MCTS 分别提升 13.2、18.7 与 9.7 个百分点；完整系统在 90.9% 平均覆盖率下取得 94.5%～100% 的条件准确率，将期望校准误差由 0.212 降至 0.067，并把证据掩蔽不可答集与类型冲突不可答集上的幻觉率分别降至 1.6% 与 11.4%。消融实验显示，大模型先验是性能提升的主要来源，A* 是三跳路径发现的主要搜索器，证据与校准共同实现了风险与覆盖的平衡；同时也应承认，MCTS 与 GA 在当前数据上贡献有限，类型冲突场景下仍有误作答，MetaQA 的小规模关系空间也限制了结论的外推。"
    )
    pb.p(
        "总体而言，本文的价值在于提供一个可解释、可复现、可拒答的多跳推理基线系统：它把大模型放在合适的位置，把搜索、证据与校准放在可检查的环节中，并通过真实的实验数据与消融分析说明每个组件的作用与边界。后续工作将围绕更大规模知识图谱、更强证据重排、分层校准与主题类型一致性校验展开，并探索该方法在低资源语言与跨语言检索增强场景中的扩展应用。"
    )


REFERENCES = [
    "Zhang Y, Dai H, Kozareva Z, Smola A J, Song L. Variational reasoning for question answering with knowledge graph[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2018, 32(1): 6069-6076.",
    "Lan Y, He G, Jiang J, Zhao W X, Wen J R. Complex knowledge base question answering: A survey[J]. IEEE Transactions on Knowledge and Data Engineering, 2023, 35(11): 11196-11215.",
    "Ji S, Pan S, Cambria E, Marttinen P, Yu P S. A survey on knowledge graphs: Representation, acquisition, and applications[J]. IEEE Transactions on Neural Networks and Learning Systems, 2022, 33(2): 494-514.",
    "Berant J, Chou A, Frostig R, Liang P. Semantic parsing on Freebase from question-answer pairs[C]//Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing. 2013: 1533-1544.",
    "Yih W T, Chang M W, He X, Gao J. Semantic parsing via staged query graph generation for question answering over knowledge bases[C]//Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics. 2016: 1034-1044.",
    "Sun H, Bedrax-Weiss T, Cohen W W. PullNet: Open domain question answering with iterative retrieval on knowledge bases and text[C]//Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing. 2019: 2380-2390.",
    "Saxena A, Tripathi A, Talukdar P. Improving multi-hop question answering over knowledge graphs using knowledge base embeddings[C]//Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics. 2020: 4498-4507.",
    "Das R, Dhuliawala S, Zaheer M, Vilnis L, Durugkar I, Krishnamurthy A, Smola A, McCallum A. Go for a walk and arrive at the answer: Reasoning over paths in knowledge bases using reinforcement learning[C]//International Conference on Learning Representations. 2018.",
    "Xiong W, Hoang T, Wang W Y. DeepPath: A reinforcement learning method for knowledge graph reasoning[C]//Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing. 2017: 564-573.",
    "Guu K, Miller J, Liang P. Traversing knowledge graphs in vector space[C]//Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing. 2015: 318-327.",
    "Lewis P, Perez E, Piktus A, Petroni F, Karpukhin V, Goyal N, Küttler H, Lewis M, Yih W T, Rocktäschel T, Riedel S, Kiela D. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems. 2020: 9459-9474.",
    "Gao Y, Xiong Y, Gao X, Jia K, Pan J, Bi Y, Dai Y, Sun J, Wang M, Wang H. Retrieval-augmented generation for large language models: A survey[J]. arXiv preprint arXiv:2312.10997, 2023.",
    "Wei J, Wang X, Schuurmans D, Bosma M, Ichter B, Xia F, Chi E, Le Q V, Zhou D. Chain-of-thought prompting elicits reasoning in large language models[C]//Advances in Neural Information Processing Systems. 2022: 24824-24837.",
    "Yao S, Zhao J, Yu D, Du N, Shafran I, Narasimhan K, Cao Y. ReAct: Synergizing reasoning and acting in language models[C]//International Conference on Learning Representations. 2023.",
    "Yao S, Yu D, Zhao J, Shafran I, Griffiths T L, Cao Y, Narasimhan K. Tree of thoughts: Deliberate problem solving with large language models[C]//Advances in Neural Information Processing Systems. 2023.",
    "Edge D, Trinh H, Cheng N, Bradley J, Chao A, Mody A, Truitt S, Metropolitansky D, Ness R O, Larson J. From local to global: A graph RAG approach to query-focused summarization[J]. arXiv preprint arXiv:2404.16130, 2024.",
    "Ji Z, Lee N, Frieske R, Yu T, Su D, Xu Y, Ishii E, Bang Y J, Madotto A, Fung P. Survey of hallucination in natural language generation[J]. ACM Computing Surveys, 2023, 55(12): 1-38.",
    "Huang L, Yu W, Ma W, Zhong W, Feng Z, Wang H, Chen Q, Peng W, Feng X, Qin B, Liu T. A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions[J]. arXiv preprint arXiv:2311.05232, 2023.",
    "Hart P E, Nilsson N J, Raphael B. A formal basis for the heuristic determination of minimum cost paths[J]. IEEE Transactions on Systems Science and Cybernetics, 1968, 4(2): 100-107.",
    "Kocsis L, Szepesvári C. Bandit based Monte-Carlo planning[C]//Machine Learning: ECML 2006. Berlin: Springer, 2006: 282-293.",
    "Browne C B, Powley E, Whitehouse D, Lucas S M, Cowling P I, Rohlfshagen P, Tavener S, Perez D, Samothrakis S, Colton S. A survey of Monte Carlo tree search methods[J]. IEEE Transactions on Computational Intelligence and AI in Games, 2012, 4(1): 1-43.",
    "Holland J H. Adaptation in Natural and Artificial Systems[M]. Ann Arbor: University of Michigan Press, 1975.",
    "Deb K, Pratap A, Agarwal S, Meyarivan T. A fast and elitist multiobjective genetic algorithm: NSGA-II[J]. IEEE Transactions on Evolutionary Computation, 2002, 6(2): 182-197.",
    "Reimers N, Gurevych I. Sentence-BERT: Sentence embeddings using Siamese BERT-networks[C]//Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing. 2019: 3982-3992.",
    "Qwen Team. Qwen2.5 technical report[J]. arXiv preprint arXiv:2412.15115, 2024.",
    "Guo C, Pleiss G, Sun Y, Weinberger K Q. On calibration of modern neural networks[C]//Proceedings of the 34th International Conference on Machine Learning. 2017: 1321-1330.",
    "Platt J. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods[M]//Advances in Large Margin Classifiers. Cambridge, MA: MIT Press, 1999: 61-74.",
    "Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, Blondel M, Prettenhofer P, Weiss R, Dubourg V, Vanderplas J, Passos A, Cournapeau D, Brucher M, Perrot M, Duchesnay É. Scikit-learn: Machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
    "Paszke A, Gross S, Massa F, Lerer A, Bradbury J, Chanan G, Killeen T, Lin Z, Gimelshein N, Antiga L, Desmaison A, Köpf A, Yang E, DeVito Z, Raison M, Tejani A, Chilamkurthy S, Steiner B, Fang L, Bai J, Chintala S. PyTorch: An imperative style, high-performance deep learning library[C]//Advances in Neural Information Processing Systems. 2019: 8024-8035.",
]
