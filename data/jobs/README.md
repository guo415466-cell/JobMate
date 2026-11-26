# JD 测试集

`jobs.json` 保存从三张真实岗位截图中整理出的结构化 JD，用于 JobMate 的岗位要求提取、经历检索和匹配分析验证。原始截图未复制到项目中；每条记录保留了来源文件名，便于人工核对。

## 记录结构

- `id`：测试用岗位唯一标识。
- `title`、`title_as_shown`：规范岗位名称及截图可见标题。
- `company`、`location`、`experience_range_years`、`education_requirement`：可见的岗位元数据；截图未显示的信息留空。
- `salary`：原始薪资文本及可解析的月薪范围、薪资发放月数；未显示的信息为 `null`。
- `summary`：岗位概述；截图没有概述时为 `null`。
- `responsibilities`：岗位职责原文整理。
- `requirements`：任职要求原文整理。
- `preferred_qualifications`：优先考虑或加分项；未出现时为空数组。
- `benefits`：截图中可见的福利标签。
- `tags`：从岗位描述中抽取的技术与能力关键词，供检索查询和分析使用。
- `source`：截图来源及转录说明。

## 整理约定

- 保留岗位原意，做必要的空格、标点和术语格式统一，不补写截图中没有的信息。
- 标题截断、公司字段缺失等不确定信息通过 `source.notes` 说明。
- 此数据集只用于开发和质量验证，不代表招聘方后续仍在招聘或岗位条件未变化。
