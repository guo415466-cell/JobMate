# JobMate AI

基于 RAG 与 Workflow 的智能求职助手。通过构建个人职业经历知识库，帮助用户分析个人经历与目标岗位的匹配程度，识别能力差距，并制定针对性的补充计划。

项目围绕真实求职场景实践 RAG、Workflow、状态管理、工具调用与 Agent 工程能力。

## 项目目标

JobMate AI 将个人职业经历作为可信的事实来源，结合目标岗位描述（JD），完成从岗位要求分析、经历检索、匹配判断到能力补充规划的完整闭环。

## 当前功能

- **经历索引**：维护个人经历 JSON 后运行 `index`。JobMate 将项目拆成事件，保留事件 ID、原文摘录和父级上下文。
- **岗位匹配**：`analyze` 支持样例岗位和 JD 文本文件。报告包含岗位要求摘要、整体匹配判断，以及逐条结论、经历证据和待补证据。CLI 将 Markdown 或 JSON 输出到标准输出。

## 待完成

| 优先级 | 任务 |
| --- | --- |
| P0 | 使用真实模型运行 `job_002`、`job_001` 和 `job_003`，抽查匹配结论能否回指经历原文，以及缺口是否指出所需证据。 |
| P1 | 在本地保存分析输入和报告，便于复现和回看。 |
| P2 | 提供 FastAPI 分析接口和 React 面板，支持录入 JD、触发分析、查看运行状态和报告。 |
| 后续扩展 | 经历新增、查看、修改和删除，按岗位组织简历材料，管理和对比分析历史。 |
| 后续扩展 | 按优先级制定学习与实践计划，跟踪进展并根据目标和新经历调整。 |
| 后续探索 | 多 Agent 分工与协作。 |

真实 JD 验收步骤见 [开发计划的 T5](PLAN.md#t5--用真实-jd-完成端到端验收)。

## 岗位分析流程

```mermaid
sequenceDiagram
    participant Exp as 用户个人经历
    participant JD as 工作 JD
    participant App as JobMate 本地流程
    participant DB as 本地事件索引
    participant LLM as 大语言模型（DeepSeek）

    Note over Exp,DB: 建立个人经历索引（index）
    Exp->>App: 读取经历 JSON
    App->>LLM: 发送项目资料，拆分事件
    LLM-->>App: 返回事件标题和原文摘录
    App->>LLM: 发送项目资料和事件列表，判定父子关系
    LLM-->>App: 返回事件与直接父节点的映射
    App->>DB: 发布事件 ID、文本和元数据

    Note over JD,LLM: 分析岗位匹配（analyze）
    JD->>App: 读取岗位样例或 JD 文本文件
    App->>LLM: 发送 JD，提取岗位要求
    LLM-->>App: 返回要求摘要、逐条要求及 JD 原句
    App->>App: 核对原句，生成要求编号
    DB-->>App: 读取全部事件
    App->>App: 本地 BGE 批量评分，每条查询取 Top 3
    App->>App: 关联要求编号与候选，按经历 ID 去重
    App->>LLM: 发送要求清单、候选映射和去重后的经历文本
    loop 按需补充检索（匹配最多调用 DeepSeek 5 次）
        LLM-->>App: 调用 search_experiences，返回要求编号和自拟查询
        App->>App: 用本地 BGE 检索，将候选归入对应要求
        App->>LLM: 回填工具结果
    end
    LLM-->>App: 返回逐条匹配结论、证据摘录和待补证据
    App->>App: 核对经历 ID 和原文摘录，记录各项待补证据
    alt 默认 Markdown
        App->>LLM: 提交已校验的结构化报告
        LLM-->>App: 返回 Markdown 正文
        App->>App: 校验要求编号并输出 Markdown
    else --format json
        App->>App: 输出结构化 JSON
    end
```

字段定义见 [数据结构字段表](DATA_FIELDS.md)。

## 运行个人经历检索和岗位分析

JobMate 在本地保存经历事件，并按岗位要求对全部事件打分。使用 Python 3.10 或更新版本。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
# 在当前终端设置 DEEPSEEK_API_KEY 后运行
python -m jobmate.cli index
python -m jobmate.cli search "负责 Android 跨端页面开发、业务流程设计和跨团队联调"
```

每次运行 `index` 都读取经历文件，对每个有可引用原文的项目调用 DeepSeek 两次。第一次拆分事件，第二次判定父子关系。JobMate 校验原文和父子关系，再发布新事件索引。请在运行前设置 `DEEPSEEK_API_KEY`。更新经历文件后重新运行 `index` 即可。生成或写入失败时，查询仍使用上一版已发布索引。

首次查询会下载 `BAAI/bge-reranker-base`。Sentence Transformers 的 `CrossEncoder.predict()` 在本机对每条查询与全部事件的配对批量评分，默认返回前三条。结果包含事件 ID、原文、父节点上下文和相关性分数 `score`，分数越高排名越靠前。

新索引保存在 `data/chroma/events.json`。发布时为每条记录生成 `ranking_text`，按祖父、父、当前事件的顺序拼接最多两层上级背景和事件原文。重排读取该字段，匹配阶段继续使用独立的事件原文和父级上下文。已有 Chroma 索引可直接提供事件原文。可通过 `--experiences`、`--chroma-dir` 和 `--model` 覆盖默认配置，也可用 `JOBMATE_RERANKER_MODEL` 指定模型。

当前 JD 验证集位于 `data/jobs/jobs.json`，包含从三张真实岗位截图整理的结构化职位信息。字段说明及整理边界见 `data/jobs/README.md`。

运行岗位分析前先执行上面的安装和 `index` 命令，并在当前终端设置 `DEEPSEEK_API_KEY`。可用 `JOBMATE_LLM_MODEL` 指定模型，默认为 `deepseek-flash`。

```bash
python -m jobmate.cli analyze --job-id job_002
python -m jobmate.cli analyze --jd-file /path/to/jd.txt
python -m jobmate.cli analyze --job-id job_002 --format json
```

每份 JD 由 DeepSeek 调用一次提取要求。`ExperienceRetriever.search_many()` 读取本地事件索引，用 BGE 为每条要求选出最多三条候选事件。随后 LangGraph 的 `match` 节点最多调用 DeepSeek 五次。模型可以调用 `search_experiences`，用自拟查询获取补充证据，也可以提交最终结论。若到达第五次调用，该轮只接受最终结论。JobMate 在本地按要求编号验证候选 ID 和原文摘录。默认额外调用一次 DeepSeek，由模型根据已校验的结论直接撰写 Markdown，报告输出到标准输出。用 `--format json` 可直接输出结构化报告，跳过写作调用。`assessments` 包含逐条结论、证据摘录和待补证据。证据不足表示本次检索的候选无法支持该项。

### 用 LangSmith 查看运行轨迹

追踪默认关闭。需要调试时，在 LangSmith 创建 Agent，再将以下配置保存到项目根目录的 `.env`。CLI 启动时自动读取该文件，已设置的终端环境变量优先。`.env` 已排除出 Git。现有的 `DEEPSEEK_API_KEY` 仍用于模型请求。

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<LangSmith API Key>
LANGSMITH_AGENT_ID=jobmate
LANGSMITH_AGENT_ENVIRONMENT=local
```

在 LangSmith 打开该 Agent 环境中的最新 trace，展开 `match`。初始本地事件检索直接位于 `match` 下。每个 `Match iteration` 显示本轮 DeepSeek 调用、实际执行的补充检索，以及回填给模型的各个工具结果。可用工具 span 的 `tool_call_id` 对照下一轮模型输入。追踪不会增加模型调用。

开启追踪后，采集的提示词、岗位描述、个人经历、工具结果和报告可能上传到 LangSmith。建议先使用脱敏 JD 和脱敏经历索引。只查看运行链路和耗时时，可设置 `LANGSMITH_HIDE_INPUTS=true` 和 `LANGSMITH_HIDE_OUTPUTS=true`。把 `.env` 中的 `LANGSMITH_TRACING` 设为 `false` 可关闭追踪。多 workspace 或非默认区域的配置见 [LangSmith 官方文档](https://docs.langchain.com/langsmith/trace-with-langgraph)。

## 设计原则

1. **经历与简历分离**：职业经历是统一事实来源；简历是针对不同岗位组织的展示材料。
2. **检索与分析分离**：RAG 负责寻找相关经历，LLM 负责理解岗位要求并进行分析。
3. **结论关联证据**：分析结果尽可能关联具体经历，避免无依据地推断个人能力。
4. **流程可追踪**：各阶段定义清晰的输入和输出，便于检查与优化。
5. **结果可迭代**：能力差距可以转化为补充计划，后续通过更新个人经历持续改进分析。

## 技术方向

| 模块 | 技术方向 | 主要职责 |
| --- | --- | --- |
| 前端 | React、TypeScript、Vite | 页面与交互 |
| 后端 | Python、FastAPI | API 服务与业务逻辑 |
| Workflow | LangGraph | 流程编排、状态管理与条件路由 |
| LLM | DeepSeek API | 岗位要求提取和匹配判断 |
| 本地重排 | BGE reranker base | 批量评估查询与事件原文的相关性 |
| 业务数据 | JSON | 当前用于保存经历事件和样例 JD，后续用于保存简历关联信息和分析报告 |

简历 PDF 上传、解析与文件存储暂缓实现；只有在后续明确纳入简历导入功能时再选型。

以上为项目的目标技术方向，具体实现可随开发阶段调整。

## Agent 演进路线

采用渐进式设计，先验证稳定的业务 Workflow 和 RAG 效果，再逐步增加自主决策能力。

| 阶段 | 方向 | 目标 |
| --- | --- | --- |
| Phase 1 | 固定 Workflow | LangGraph 核心流程已实现，真实 JD 验收待完成 |
| Phase 2 | Single Agent | 已实现按需调用补充检索工具和有界循环 |
| Phase 3 | Multi-Agent | 待探索复杂任务拆分与子 Agent 协作 |

后续可逐步探索 Planning、Reflection、Context Management 与 Multi-Agent 协作。

## 项目实践重点

- **RAG**：构建个人职业经历知识库并检索相关证据。
- **Workflow**：编排完整的岗位分析业务流程。
- **State Management**：管理流程状态与上下文。
- **Tool Calling**：将业务能力封装为可调用工具。
- **Reflection**：检查分析结论与证据的一致性，提高结果可靠性。
- **Agent**：从固定流程逐步演进到具备自主决策能力的系统。

## 项目愿景

构建一个能够理解岗位要求、检索个人经历、分析匹配程度、识别能力差距并制定补充计划的智能求职助手。
