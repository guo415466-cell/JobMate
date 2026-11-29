"""经历事件索引与查询。源经历仅在建立索引时读取。"""

from __future__ import annotations

import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from langsmith import traceable
from sentence_transformers import CrossEncoder

from jobmate.chunking import split_experience


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIENCES_PATH = PROJECT_ROOT / "data" / "experiences" / "experiences.json"
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "data" / "chroma"
DEFAULT_MODEL_NAME = "BAAI/bge-reranker-base"
DEFAULT_TOP_K = 3
COLLECTION_NAME = "jobmate_experiences"


class ExperienceRetriever:
    """发布事件文本，并对全部候选事件做本地重排。"""

    def __init__(
        self,
        experiences_path: Path = DEFAULT_EXPERIENCES_PATH,
        chroma_path: Path = DEFAULT_CHROMA_PATH,
        model_name: Optional[str] = None,
    ) -> None:
        self.experiences_path = Path(experiences_path)
        self.chroma_path = Path(chroma_path)
        self.model_name = model_name or os.getenv("JOBMATE_RERANKER_MODEL", DEFAULT_MODEL_NAME)
        self._model: Optional[CrossEncoder] = None
        self._active_index = self.chroma_path / "active_event_index"
        self._event_file = self.chroma_path / "events.json"

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    def _load_records(self) -> dict[str, dict]:
        try:
            records = json.loads(self._event_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if not (self.chroma_path / "chroma.sqlite3").is_file():
                raise RuntimeError("尚无经历事件，请先运行 index") from None
            import chromadb

            client = chromadb.PersistentClient(path=str(self.chroma_path))
            name = (
                self._active_index.read_text().strip()
                if self._active_index.exists()
                else COLLECTION_NAME
            )
            old = client.get_collection(name, embedding_function=None).get(
                include=["documents", "metadatas"]
            )
            records = [
                {**(metadata or {}), "id": record_id, "document": document}
                for record_id, document, metadata in zip(
                    old["ids"], old["documents"], old["metadatas"], strict=True
                )
            ]
        return {record["id"]: record for record in records}

    def index_experiences(self) -> int:
        """完整重建事件索引，成功后一次性发布。"""
        with self.experiences_path.open(encoding="utf-8") as file:
            experiences = json.load(file)
        if not isinstance(experiences, list):
            raise ValueError("经历数据文件顶层必须是 JSON 数组")

        project_ids = set()
        nodes = []
        project_periods = {}
        for experience in experiences:
            if not isinstance(experience, dict):
                raise ValueError("每条经历必须是 JSON 对象")
            project_id = experience.get("id")
            if not isinstance(project_id, str) or not project_id.strip() or "#" in project_id:
                raise ValueError("经历 id 必须是非空字符串且不能包含 #")
            project_id = project_id.strip()
            if project_id in project_ids:
                raise ValueError(f"经历 id 重复：{project_id}")
            project_ids.add(project_id)
            period = experience.get("period")
            if isinstance(period, str) and period.strip():
                project_periods[project_id] = period.strip()
            nodes.extend(split_experience({**experience, "id": project_id}))

        records = []
        for node in nodes:
            record = {"id": node.id, "title": node.title, "document": node.document, "kind": "event"}
            if node.parent_id:
                record["parent_id"] = node.parent_id
            period = project_periods.get(node.id.split("#", 1)[0])
            if period:
                record["period"] = period
            records.append(record)

        return self._publish_records({record["id"]: record for record in records})

    def _publish_records(self, records: dict[str, dict]) -> int:
        rows = [
            dict(record, ranking_text=self._ranking_text(record, records))
            for record in records.values()
        ]
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.chroma_path, delete=False
        ) as pending:
            path = Path(pending.name)
            try:
                json.dump(rows, pending, ensure_ascii=False, indent=2)
                pending.write("\n")
                pending.close()
                path.replace(self._event_file)
            finally:
                path.unlink(missing_ok=True)
        return len(rows)

    @staticmethod
    def _parent_context(records: dict[str, dict], parent_id: str | None) -> list[dict]:
        context = []
        for _ in range(2):
            if not parent_id:
                break
            if parent_id not in records:
                raise RuntimeError(f"索引缺少父节点：{parent_id}")
            parent = records[parent_id]
            context.append({key: parent[key] for key in ("id", "title", "document")})
            parent_id = parent.get("parent_id")
        return context

    def _ranking_text(self, record: dict, records: dict[str, dict]) -> str:
        context = self._parent_context(records, record.get("parent_id"))
        if not context:
            return record["document"]
        sections = [
            f"上级背景（{parent['title']}）：{parent['document']}"
            for parent in reversed(context)
        ]
        sections.append(f"当前事件（{record['title']}）：{record['document']}")
        return "\n\n".join(sections)

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        """返回按相关性排序的经历证据。"""
        return self.search_many([query], top_k=top_k)[0]

    @traceable(name="Experience reranking", run_type="retriever")
    def search_many(
        self, queries: Sequence[str], top_k: int = DEFAULT_TOP_K
    ) -> List[List[Dict[str, Any]]]:
        """批量检索，按输入顺序返回每条查询的命中列表。"""
        texts = [query.strip() for query in queries]
        if any(not text for text in texts):
            raise ValueError("岗位要求查询不能为空")
        if top_k < 1:
            raise ValueError("top_k 必须大于 0")
        if not texts:
            return []
        records = self._load_records()
        candidates = [
            record for record in records.values()
            if record.get("kind", "event") == "event"
        ]
        if not candidates:
            raise RuntimeError("尚无经历事件，请先运行 index")

        ranking_texts = [
            record.get("ranking_text") or self._ranking_text(record, records)
            for record in candidates
        ]
        pairs = [(query, ranking_text) for query in texts for ranking_text in ranking_texts]
        scores = iter(self.model.predict(pairs, show_progress_bar=False))
        groups = []
        for _ in texts:
            ranked = sorted(
                ((float(next(scores)), record) for record in candidates),
                key=lambda scored: (-scored[0], scored[1]["id"]),
            )
            hits = []
            for score, record in ranked[:top_k]:
                item = dict(record, score=score)
                item.pop("experience_id", None)
                item.pop("ranking_text", None)
                item["context"] = self._parent_context(records, item.get("parent_id"))
                if isinstance(item.get("skills"), str):
                    item["skills"] = json.loads(item["skills"])
                hits.append(item)
            groups.append(hits)
        return groups
