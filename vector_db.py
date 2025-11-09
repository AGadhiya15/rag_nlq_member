from __future__ import annotations
import os
from typing import Optional, Dict, Any, List, Set
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams,Distance,PointStruct,Filter,FieldCondition,MatchValue


class QdrantStorage:

    def __init__(
        self,
        url: Optional[str] = None,
        collection: Optional[str] = None,
        dim: Optional[int] = None,
    ):
        self.url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.collection = collection or os.getenv("QDRANT_COLLECTION", "docs")
        self.dim = int(dim or os.getenv("QDRANT_DIM", "3072"))

        # If using Qdrant Cloud, you can set QDRANT_API_KEY in env; client will pick it up if needed.
        api_key = os.getenv("QDRANT_API_KEY")

        self.client = QdrantClient(url=self.url, api_key=api_key, timeout=30)

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )

    def upsert(self, ids: List[str], vectors: List[List[float]], payloads: List[Dict[str, Any]]):
        hardened: List[Dict[str, Any]] = []
        for p in payloads:
            hardened.append(
                {
                    "text": (p.get("text") or p.get("message") or "").strip(),
                    "source": (p.get("source") or "messages_api"),
                    "member": (p.get("member") or p.get("user_name") or "").strip(),
                    "date": (p.get("date") or p.get("timestamp") or "").strip(),
                    "message_id": (p.get("message_id") or p.get("id") or ""),
                }
            )

        points = [
            PointStruct(id=ids[i], vector=vectors[i], payload=hardened[i])
            for i in range(len(ids))
        ]
        self.client.upsert(self.collection, points=points)

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        member: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        If 'member' is provided, we apply a Qdrant payload filter: payload.member == member
        """
        qfilter = None
        if member:

            qfilter = Filter(
                must=[FieldCondition(key="member", match=MatchValue(value=member))]
            )

        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            with_payload=True,
            limit=top_k,
            query_filter=qfilter,
        )

        contexts: List[str] = []
        sources: Set[str] = set()

        for r in results:
            payload = getattr(r, "payload", None) or {}
            text = (payload.get("text") or "").strip()
            source = payload.get("source") or ""
            name = payload.get("member") or ""
            date = payload.get("date") or ""

            if text:
                decorated = f"Member: {name} | Date: {date} | Message: {text}"
                contexts.append(decorated)
                if source:
                    sources.add(source)

        return {"contexts": contexts, "sources": list(sources)}
