<<<<<<< HEAD
=======
# SurvAgent_for_Epidemiology
1. 先把基因信息按功能模块重新组织； 2. 再把这些功能模块与临床结局关联起来； 3. 最后借助病例库和推理链，把“统计特征”转成“可解释的预后判断线索”。
>>>>>>> 67071f3
# 慢性病 SurvAgent 迁移学习项目

这个项目基于原始 `SurvAgent_复现代码` 骨架，迁移为一个**面向慢性病遗传流行病学**的学习型原型。当前版本保留了 `GenAgent + CoT + RAG + prediction` 的整体结构，但将原本的**肿瘤 + WSI** 语义改造成了 **慢性病 + 临床表型** 语义，并默认使用**模拟 RNA-seq / CNV / 临床表型 / 生存结局数据**在 **CPU** 上运行。

## 项目目标

1. 拆解 SurvAgent 遗传模块的核心逻辑。
2. 用模拟数据复现慢性病跨病种版的遗传分析流程。
3. 保留可选 LLM 接口，但默认使用 mock 推理。
4. 为后续接入真实慢性病队列保留接口。

## 当前结构

```text
SurvAgent_复现代码/
├─ main.py
├─ config.json
├─ requirements.txt
├─ README.md
├─ QUICKSTART.md
├─ docs/
│  ├─ 01_文献遗传模块拆解.md
│  ├─ 02_慢性病迁移分析.md
│  └─ 03_模拟数据设计.md
├─ data/
│  └─ simulated/
├─ output/
├─ examples/
│  └─ demo.py
└─ src/
   ├─ agents.py
   ├─ cot.py
   ├─ data_preprocessing.py
   ├─ gene_sets.py
   ├─ prediction.py
   ├─ rag.py
   └─ simulation.py
```

## 核心改造点

- `wsi_report` → `clinical_report`
- `cancer_type` → `disease_group`
- 癌症功能基因集 → 慢性病功能基因集
- 病理风险词规则 → 临床表型风险规则
- 大模型/FAISS 强依赖 → 轻量 CPU 方案

## 学习文档导航

- `docs/01_文献遗传模块拆解.md`：遗传模块拆解与当前项目映射
- `docs/02_慢性病迁移分析.md`：从肿瘤场景迁移到慢性病场景的核心逻辑
- `docs/03_模拟数据设计.md`：当前模拟队列的字段与生成原则
- `docs/04_学习笔记.md`：面向慢性病流行病学博士的系统学习笔记
- `docs/05_传统方法对比.md`：与单基因分析、GWAS、GSEA、Cox、PRS 等方法的对比

## 如何运行

```bash
pip install -r requirements.txt
python main.py --mode single
python main.py --mode batch --patients 24
python main.py --mode evaluate --patients 30
python main.py --mode export-data --patients 180
python examples/demo.py
```

## 模拟数据说明

默认会生成三类慢性病场景：

- CVD
- T2D
- CKD

每个模拟患者都包含：

- `expression_data`：小型 RNA-seq 风格表达矩阵
- `mutation_data`：CNV/异常率风格矩阵
- `clinical_features`：年龄、BMI、SBP、HbA1c、eGFR、CRP、吸烟、共病数等
- `clinical_report`：自动拼接的临床表型文本
- `survival_time` / `event_status`

导出后可在 `data/simulated/` 中看到：

- `expression_matrix.csv`
- `cnv_matrix.csv`
- `clinical_features.csv`
- `survival_outcomes.csv`
- `gene_category_map.json`

## 模块说明

- `src/data_preprocessing.py`：慢性病基因模块统计特征计算
- `src/agents.py`：基因分析代理、临床属性代理、推理代理
- `src/cot.py`：CoT 生成与存储，默认 mock
- `src/rag.py`：基于 TF-IDF 的轻量病例检索与报告生成
- `src/prediction.py`：分层风险预测与评估
- `src/simulation.py`：模拟队列生成与导出
- `src/gene_sets.py`：慢性病功能基因集和轻量知识库

## 适合什么用途

这个版本更适合：

- 博士阶段方法学习
- 文献方法迁移练习
- 后续真实慢性病队列接入前的原型验证

不适合直接当作真实临床预测模型使用。
