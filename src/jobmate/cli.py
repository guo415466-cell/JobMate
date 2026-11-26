"""个人经历 RAG 的命令行入口。

使用示例（在项目根目录、激活虚拟环境后运行）：

    python -m jobmate.cli index
    python -m jobmate.cli search "Flutter 跨端开发和性能优化" --top-k 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jobmate.rag import DEFAULT_CHROMA_PATH, DEFAULT_EXPERIENCES_PATH, ExperienceRetriever


def main() -> None:
    # 定义 index（嵌入并入库）和 search（按岗位要求检索）两个子命令。
    parser = argparse.ArgumentParser(description="JobMate 个人经历 RAG 检索")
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
        help="Chroma 本地持久化目录",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Sentence Transformers 模型名（默认读取 JOBMATE_EMBEDDING_MODEL）",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="向量化并写入全部个人经历")
    search_parser = commands.add_parser("search", help="按岗位要求检索相关经历")
    search_parser.add_argument("query", help="岗位职责或能力要求文本")
    search_parser.add_argument("--top-k", type=int, default=3, help="返回结果数，默认 3")
    args = parser.parse_args()

    retriever = ExperienceRetriever(
        experiences_path=args.experiences,
        chroma_path=args.chroma_dir,
        model_name=args.model,
    )
    if args.command == "index":
        count = retriever.index_experiences()
        print("已写入/更新 {} 条个人经历。".format(count))
        print("Chroma 持久化目录：{}".format(args.chroma_dir))
        return

    hits = retriever.search(args.query, top_k=args.top_k)
    print(json.dumps(hits, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
