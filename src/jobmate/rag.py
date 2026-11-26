"""个人经历 RAG 检索模块。

主要职责是把 JSON 中的结构化经历整理成文本，使用 BGE 将经历文本嵌入为向量，
再把向量、经历文本和来源元数据写入 Chroma collection；查询时将岗位要求嵌入，
从 collection 中检索相似经历作为证据。

注意：嵌入的是整理后的经历文本，不是 JSON 对象本身；ID 和其他结构化字段作为
记录信息与向量一起保存，便于检索结果回指原始经历。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIENCES_PATH = PROJECT_ROOT / "data" / "experiences" / "experiences.json"
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "data" / "chroma"
DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
COLLECTION_NAME = "jobmate_experiences"


@dataclass
class ExperienceRecord:
    """A normalized experience record and its searchable representation."""

    id: str
    title: str
    organization: str
    role: str
    period: str
    source: str
    skills: List[str]
    document: str


def _join_values(value: Any) -> str:
    if isinstance(value, list):
        return "；".join(str(item) for item in value if item)
    return str(value or "")


def experience_to_record(experience: Dict[str, Any]) -> ExperienceRecord:
    """把一条结构化经历整理成待嵌入的文本，同时保留检索所需的元数据。"""
    record_id = str(experience["id"]).strip()
    if not record_id:
        raise ValueError("每条经历都必须包含非空 id")

    skills = [str(item).strip() for item in experience.get("skills", []) if str(item).strip()]
    parts = [
        "经历标题：" + str(experience.get("title", "")),
        "组织：" + str(experience.get("organization", "")),
        "岗位：" + str(experience.get("role", "")),
        "时间：" + str(experience.get("period", "")),
        "项目背景：" + str(experience.get("background", "")),
        "职责：" + _join_values(experience.get("responsibilities", [])),
        "具体行动：" + _join_values(experience.get("actions", [])),
        "结果：" + _join_values(experience.get("results", [])),
        "技术与能力关键词：" + "、".join(skills),
    ]
    document = "\n".join(part for part in parts if part.split("：", 1)[-1].strip())
    if not document:
        raise ValueError("经历记录没有可用于检索的文本：" + record_id)

    return ExperienceRecord(
        id=record_id,
        title=str(experience.get("title", "")),
        organization=str(experience.get("organization", "")),
        role=str(experience.get("role", "")),
        period=str(experience.get("period", "")),
        source=str(experience.get("source", "")),
        skills=skills,
        document=document,
    )


class ExperienceRetriever:
    """负责经历文本嵌入、Chroma 入库及岗位要求检索。

    ``index_experiences`` 将结构化经历中的可检索内容编码成向量并保存；
    ``search`` 将查询文本编码成向量，再返回相似经历及其证据。
    """

    def __init__(
        self,
        experiences_path: Path = DEFAULT_EXPERIENCES_PATH,
        chroma_path: Path = DEFAULT_CHROMA_PATH,
        model_name: Optional[str] = None,
    ) -> None:
        self.experiences_path = Path(experiences_path)
        self.chroma_path = Path(chroma_path)
        self.model_name = model_name or os.getenv("JOBMATE_EMBEDDING_MODEL", DEFAULT_MODEL_NAME)
        self._model: Optional[SentenceTransformer] = None
        self._collection: Any = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def collection(self) -> Any:
        if self._collection is None:
            self.chroma_path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.chroma_path))
            self._collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine", "embedding_model": self.model_name},
            )
        return self._collection

    def load_experiences(self) -> List[ExperienceRecord]:
        with self.experiences_path.open("r", encoding="utf-8") as file:
            raw_experiences = json.load(file)
        if not isinstance(raw_experiences, list):
            raise ValueError("经历数据文件顶层必须是 JSON 数组")

        records = [experience_to_record(item) for item in raw_experiences]
        ids = [record.id for record in records]
        if len(ids) != len(set(ids)):
            raise ValueError("经历数据中存在重复 id")
        return records

    def index_experiences(self) -> int:
        """嵌入并批量写入所有本地经历，返回处理的经历条数。

        每条记录的 document 文本生成一个向量；相同位置的 ID、向量、文本和
        metadata 属于同一条经历。使用 upsert，因此重复运行会更新已有 ID。
        """
        records = self.load_experiences()
        if not records:
            return 0

        # 在这里执行嵌入：每条经历的 document 文本对应生成一个向量。
        embeddings = self.model.encode(
            [record.document for record in records],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        # 将向量、原文和可回溯的经历元数据按相同顺序批量写入 collection。
        self.collection.upsert(
            ids=[record.id for record in records],
            embeddings=embeddings.tolist(),
            documents=[record.document for record in records],
            metadatas=[
                {
                    "experience_id": record.id,
                    "title": record.title,
                    "organization": record.organization,
                    "role": record.role,
                    "period": record.period,
                    "source": record.source,
                    "skills": json.dumps(record.skills, ensure_ascii=False),
                }
                for record in records
            ],
        )
        return len(records)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """嵌入岗位要求查询，并返回最相似的经历记录作为检索证据。"""
        if not query.strip():
            raise ValueError("岗位要求查询不能为空")
        if top_k < 1:
            raise ValueError("top_k 必须大于 0")
        if self.collection.count() == 0:
            raise RuntimeError("Chroma 中尚无经历，请先运行 index")

        query_embedding = self.model.encode(
            [QUERY_INSTRUCTION + query.strip()],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, Any]] = []
        result_ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for record_id, document, metadata, distance in zip(
            result_ids, documents, metadatas, distances
        ):
            item = dict(metadata or {})
            item["id"] = record_id
            item["document"] = document
            item["distance"] = float(distance)
            item["skills"] = json.loads(item.get("skills", "[]"))
            hits.append(item)
        return hits
