"""个人经历 RAG 与岗位分析的命令行入口。

`index` 调用 DeepSeek 切分并发布事件文本。`search` 使用本地 CrossEncoder
对查询与全部事件打分，将前三条结果以 JSON 打印到标准输出。

`analyze` 将岗位文本封装为 JobInput，由 build_workflow 构建的 LangGraph
工作流分析。工作流调用 DeepSeek 一次提取岗位要求，再进行 1–5 轮经历匹配。
默认模型为 deepseek-flash，
可通过 JOBMATE_LLM_MODEL 覆盖。默认的 Markdown 格式会再调用 DeepSeek
一次，将结构化报告写成 Markdown。CLI 将所选格式的报告打印到标准输出。

使用示例（在项目根目录、激活虚拟环境后运行）

    python -m jobmate.cli index
    python -m jobmate.cli search "Flutter 跨端开发和性能优化" --top-k 3
    python -m jobmate.cli analyze --jd-file ./jd.txt --format json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tracers.langchain import wait_for_all_tracers

from jobmate.rag import DEFAULT_CHROMA_PATH, DEFAULT_EXPERIENCES_PATH, DEFAULT_TOP_K, PROJECT_ROOT, ExperienceRetriever


def load_job(jobs_path: Path, job_id: str) -> dict:
    """从样例岗位 JSON 查找指定 ID，将标题、摘要和条目拼成 JobInput 所需的数据。"""
    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    for job in jobs:
        if job["id"] == job_id:
            sections = [job["title"]]
            if job.get("summary"):
                sections.append(job["summary"])
            for key, heading in (
                ("responsibilities", "岗位职责"),
                ("requirements", "任职要求"),
                ("preferred_qualifications", "加分项"),
            ):
                if job.get(key):
                    sections.append("\n".join([heading, *job[key]]))
            return {"job_id": job_id, "title": job["title"], "jd_text": "\n\n".join(sections)}
    raise ValueError(f"未找到岗位 {job_id}")


def main() -> None:
    """用 argparse 解析命令和路径，并将输入交给检索器或岗位分析工作流。"""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="JobMate 个人经历 RAG 与岗位分析")
    parser.add_argument(
        "--experiences",
        type=Path,
        default=DEFAULT_EXPERIENCES_PATH,
        help="经历 JSON 路径",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=DEFAULT_CHROMA_PATH,
        help="本地事件索引目录",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Sentence Transformers 模型名（默认读取 JOBMATE_RERANKER_MODEL）",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="按事件切分经历并重建事件索引")
    search_parser = commands.add_parser("search", help="按岗位要求检索相关经历")
    search_parser.add_argument("query", help="岗位职责或能力要求文本")
    search_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="返回结果数，默认 3")
    analyze_parser = commands.add_parser("analyze", help="分析 JD 与个人经历的匹配情况")
    analyze_parser.add_argument(
        "--format", choices=("markdown", "json"), default="markdown", help="报告格式（默认 markdown）"
    )
    job_input = analyze_parser.add_mutually_exclusive_group(required=True)
    job_input.add_argument("--job-id", help="仓库内样例岗位 ID")
    job_input.add_argument("--jd-file", type=Path, help="本地 UTF-8 JD 文本")
    args = parser.parse_args()

    retriever = ExperienceRetriever(
        experiences_path=args.experiences,
        chroma_path=args.chroma_dir,
        model_name=args.model,
    )
    if args.command == "index":
        try:
            count = retriever.index_experiences()
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"重建索引失败：{error}\n")
        print(f"已发布包含 {count} 个事件的索引。")
        print("事件索引目录：{}".format(args.chroma_dir))
        return

    if args.command == "analyze":
        # 仅在分析岗位时加载 LangGraph 工作流及其 DeepSeek 客户端。
        from jobmate.workflow import JobInput, build_workflow, deepseek_markdown

        try:
            if args.jd_file is not None:
                job = JobInput(jd_text=args.jd_file.read_text(encoding="utf-8").strip())
            else:
                job = JobInput(**load_job(PROJECT_ROOT / "data" / "jobs" / "jobs.json", args.job_id))
            writer = deepseek_markdown if args.format == "markdown" else None
            state = build_workflow(retriever, generate_markdown=writer).invoke({"job": job})
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"岗位分析失败：{error}\n")
        if args.format == "markdown":
            print(state["markdown_report"])
        else:
            print(state["report"].model_dump_json(indent=2))
        return

    hits = retriever.search(args.query, top_k=args.top_k)
    print(json.dumps(hits, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        wait_for_all_tracers()
