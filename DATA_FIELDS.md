# JobMate 数据结构字段表

本表依据当前源码和本地样例整理。类型采用 Python 写法，`None` 对应 JSON 的 `null`。样例文件中的类型是观测到的格式，工作流模型的类型和约束来自代码。

## 岗位记录

[岗位样例](data/jobs/jobs.json) 顶层为岗位对象数组。嵌套字段用点号表示。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `id` | str | 岗位唯一标识，供 `--job-id` 查找。 |
| `title` | str | 整理后的岗位名称。 |
| `title_as_shown` | str | 截图显示的岗位标题。 |
| `company` | object | 截图中的公司信息。 |
| `company.name_as_shown` | str 或 None | 截图显示的公司名称。 |
| `company.funding_stage` | str 或 None | 融资阶段。 |
| `company.employee_range` | str 或 None | 员工规模区间原文。 |
| `company.industry` | str 或 None | 公司所属行业。 |
| `location` | str | 岗位地点。 |
| `experience_range_years` | list[int] 或 None | 工作经验年限的下限和上限。 |
| `experience_requirement_as_shown` | str，可省略 | 截图显示的经验要求原文，例如「经验不限」。 |
| `education_requirement` | str | 学历要求。 |
| `salary` | object | 薪资信息。 |
| `salary.text_as_shown` | str | 截图显示的薪资原文。 |
| `salary.monthly_range_k` | list[int] | 月薪下限和上限，单位为千元。 |
| `salary.pay_periods_per_year` | int 或 None | 每年发放的薪资月数。 |
| `summary` | str 或 None | 岗位概述。 |
| `responsibilities` | list[str] | 岗位职责。 |
| `requirements` | list[str] | 任职要求。 |
| `preferred_qualifications` | list[str] | 优先条件或加分项。 |
| `benefits` | list[str] | 截图中的福利标签。 |
| `tags` | list[str] | 从岗位描述归纳的技术和能力关键词。 |
| `source` | object | 来源与转录说明。 |
| `source.type` | str | 来源类型，样例为 `screenshot`。 |
| `source.file` | str | 原始截图的文件名。 |
| `source.notes` | list[str] | 转录说明、缺失信息和待核实事项。 |

`load_job` 按 `id` 找到样例后，将标题、概述、职责、任职要求和加分项拼成 `jd_text`，返回可直接构建 `JobInput` 的字典。

## 个人经历原始记录

默认的 `data/experiences/experiences.json` 为本地文件，顶层是经历对象数组。[经历格式说明](data/experiences/README.md) · [读取与转换代码](src/jobmate/rag.py)

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `id` | str | 经历唯一标识，读取后去除首尾空白，文件内不得重复。 |
| `title` | str | 经历或项目名称。 |
| `organization` | str | 所属公司或组织。 |
| `role` | str | 担任的岗位或角色。 |
| `period` | str | 经历的时间段，保留文本格式。 |
| `background` | str | 项目背景或业务场景。 |
| `responsibilities` | list[str] | 承担的职责。 |
| `actions` | list[str] | 本人采取的具体行动。 |
| `results` | list[str] | 可追溯的交付、结果或影响。 |
| `skills` | list[str] | 技术、工具和能力关键词。 |
| `source` | str | 来源标记，例如 `resume` 或 `resume_screenshot`。 |
| `evidence_note` | str | 整理口径、证据来源或信息边界，仅作为原始记录说明。 |

转换时要求有非空 ID 和可生成检索文本的内容。缺失的文本字段通常按空字符串处理，缺失的列表字段按空列表处理。职责、行动和结果也可直接传入文本，由转换函数统一拼接。

## 检索、索引和命中结果

[检索实现](src/jobmate/rag.py)

| 对象 | 字段 | 类型 | 含义 |
| --- | --- | --- | --- |
| 事件记录及命中项 | `id` | str | 事件 ID。 |
| | `title` | str | 事件标题。 |
| | `document` | str | 事件原文，用于证据校验。 |
| | `ranking_text` | str | 重排输入，按祖父、父、当前事件的顺序拼接最多两层上级背景和事件原文。 |
| | `kind` | str | 事件记录为 `event`。 |
| | `period` | str | 原经历时间段，可省略。 |
| | `parent_id` | str | 父事件 ID，可省略。 |
| 命中项 | `score` | float | CrossEncoder 给出的相关性分数，越高越靠前。 |
| | `context` | list[dict] | 最多两层父节点，每层提供 `id`、`title`、`document`。 |
| `search_many` | `queries` | Sequence[str] | 按输入顺序传入的非空查询文本。 |
| | `top_k` | int | 每条查询的最大命中数，默认 3，必须大于 0。 |
| | 返回值 | list[list[dict]] | 按输入查询分组。空输入返回空列表。 |

`index` 将事件记录保存到 `events.json`。首次匹配和补搜都调用 `search_many` 批量打分，岗位分析从每项结果的 `id` 填充 `Candidate.experience_id`。

## 岗位分析模型

[模型与流程定义](src/jobmate/workflow.py)

| 对象 | 字段 | 类型 | 含义 |
| --- | --- | --- | --- |
| `JobInput` | `job_id` | str 或 None | 岗位 ID，默认 None。 |
| | `title` | str 或 None | 岗位标题，默认 None。 |
| | `jd_text` | str | 岗位描述全文，至少一个字符。 |
| `RequirementDraft` | `category` | str 枚举 | 要求类别，见下表。 |
| | `priority` | str 枚举 | 要求优先级，见下表。 |
| | `source_text` | str | JD 中可逐字定位的原文。 |
| | `requirement_text` | str | 整理后的独立要求，保留年限、范围和替代条件。 |
| `Extraction` | `requirement_summary` | str | 模型提取的岗位要求摘要，至少一个字符。 |
| | `requirements` | list[RequirementDraft] | 模型提取的要求草稿，至少一项。 |
| `Requirement` | `requirement_id` | str | 流程生成的要求编号，例如 `req_01`。同时继承 `RequirementDraft` 的全部字段。 |
| `Candidate` | `experience_id` | str | 候选经历 ID。 |
| | `title` | str | 候选经历标题。 |
| | `document` | str | 候选经历的检索文本，供匹配和摘录校验。 |
| `Evidence` | `experience_id` | str | 证据对应的候选经历 ID。 |
| | `excerpt` | str | 可在候选检索文本中逐字核实的摘录。 |
| `Assessment` | `requirement_id` | str | 对应的岗位要求编号。 |
| | `status` | str 枚举 | 证据支持程度，见下表。 |
| | `reason` | str | 结论依据，至少一个字符。 |
| | `evidence` | list[Evidence] | 验证后的报告中保留可核实的证据，证据不足时为空数组。 |
| | `missing_evidence` | str | 待核实的条件，完全支持时清空。 |
| `MatchResult` | `assessments` | list[Assessment] | 模型返回的判断，每条要求应恰有一条。 |
| `Report` | `job_id` | str 或 None | 输入岗位 ID，输出字段始终存在。 |
| | `title` | str 或 None | 输入岗位标题，输出字段始终存在。 |
| | `requirement_summary` | str | 岗位要求摘要。 |
| | `overall_assessment` | str | 汇总三种支持状态的条数。 |
| | `requirements` | list[Requirement] | 带编号的岗位要求。 |
| | `assessments` | list[Assessment] | 按岗位要求顺序排列的逐条判断。 |

| 字段 | 值 | 含义 |
| --- | --- | --- |
| `category` | `responsibility` | 岗位职责。 |
| | `ability` | 通用或专业能力。 |
| | `technical` | 技术、工具或工程实践。 |
| | `qualification` | 学历、经验年限等任职条件。 |
| `priority` | `required` | 必须满足的要求。 |
| | `preferred` | 优先条件或加分项。 |
| | `unspecified` | JD 未明确优先级。 |
| `status` | `supported` | 当前候选证据覆盖关键条件。 |
| | `partially_supported` | 当前候选有直接证据，且只覆盖部分条件。 |
| | `insufficient_evidence` | 本次检索的候选经历缺少可核实的支持证据。 |

## 工作流状态与模型请求

`AnalysisState` 为 LangGraph 的 `TypedDict`，字段由各节点逐步写入。调用入口传入 `job`。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `job` | JobInput | 本次分析的岗位输入。 |
| `requirement_summary` | str | 提取节点生成的要求摘要。 |
| `requirements` | list[Requirement] | 提取节点生成的要求清单。 |
| `assessments` | list[Assessment] | 匹配节点验证后的逐条结论。 |
| `report` | Report | 已校验的结构化报告，可用 `--format json` 输出。 |
| `markdown_report` | str | 默认输出，由模型根据 `report` 直接撰写。 |

| 对象 | 字段 | 类型 | 含义 |
| --- | --- | --- | --- |
| 提取请求正文 | `job_id`、`title`、`jd_text` | 同 JobInput | 序列化后的岗位输入。模型响应使用 `Extraction`。 |
| 匹配请求正文 | `requirements` | list[object] | 每项含 `Requirement` 的全部字段和 `candidate_ids`。 |
| | `requirements[].candidate_ids` | list[str] | 本轮可引用的候选经历 ID，无命中时为空列表。 |
| | `experiences` | dict[str, Candidate] | 按经历 ID 去重的候选对象，供匹配请求引用。模型响应使用 `MatchResult`。 |
| 匹配工具 `search_experiences` | `requirement_id`、`query` | str、str | 结论归属编号和 DeepSeek 自拟的检索问题。工具消息将召回的候选返给模型。 |
| 写作请求正文 | Report 的全部字段 | object | 已校验的结构化报告，模型返回 Markdown 正文。 |
| DeepSeek 请求 | `model` | str | 模型名，取自 `JOBMATE_LLM_MODEL` 或代码默认值。 |
| | `messages` | list[object] | 系统指令和包含 JSON 正文的用户消息。 |
| | `messages[].role` | str | 消息角色，代码使用 `system` 和 `user`。 |
| | `messages[].content` | str | 提示词或序列化后的请求正文。 |
| | `response_format.type` | str | 提取和匹配用 `json_object`，报告写作用 `text`。 |
| | `max_tokens` | int | 请求的最大生成 token 数，代码设为 8192。 |
| | `extra_body.thinking.type` | str | SDK 额外请求体中的思考模式，代码设为 `disabled`。 |
| DeepSeek 响应 | `choices[0].finish_reason` | str | 首个候选的结束原因，流程要求为 `stop`。 |
| | `choices[0].message.content` | str 或 None | 首个候选返回的 JSON 文本，流程要求非空。 |

## 命令行参数与检索器属性

[命令行入口](src/jobmate/cli.py) · [检索器定义](src/jobmate/rag.py)

| 对象 | 字段 | 类型 | 含义 |
| --- | --- | --- | --- |
| CLI 参数 | `experiences` | Path | 经历 JSON 路径。 |
| | `chroma_dir` | Path | 事件索引目录，兼容已有 Chroma 数据。 |
| | `model` | str 或 None | 重排模型覆盖值。 |
| | `command` | str | 子命令，取 `index`、`search` 或 `analyze`。 |
| | `query` | str | `search` 的检索文本。 |
| | `top_k` | int | `search` 的最大命中数，默认 3，必须大于 0。 |
| | `job_id` | str 或 None | `analyze` 的样例岗位 ID，与 `jd_file` 二选一。 |
| | `jd_file` | Path 或 None | `analyze` 的 UTF-8 岗位描述文件。 |
| | `format` | str | `analyze` 的输出格式，默认 `markdown`，可选 `json`。 |
| `ExperienceRetriever` | `experiences_path` | Path | 用于加载经历的 JSON 路径。 |
| | `chroma_path` | Path | 事件索引目录。 |
| | `model_name` | str | 实际使用的重排模型名，依次取显式参数、环境变量和默认配置。 |
| | `_model` | CrossEncoder 或 None | 首次访问 `model` 时初始化的模型缓存。 |
| | `model` | CrossEncoder | 批量评估查询与事件原文的相关性。 |
