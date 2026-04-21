import sys
import os
import requests
from qdrant_client import QdrantClient
from qdrant_client.http.models import Prefetch, QueryRequest
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.config import OLLAMA_BASE_URL, EMBEDDING_MODEL, RERANKER_MODEL, QDRANT_URL, COLLECTION_NAME, TOP_K_RETRIEVE, TOP_K_RERANK
from rag.indexing import get_dense_embeddings, get_sparse_embeddings

class HybridRetriever:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL)
        self.dense_embedder = get_dense_embeddings()
        self.sparse_embedder = get_sparse_embeddings()

    def _call_ollama_reranker(self, query: str, document: str) -> float:
        """
        Gửi request lên Ollama để lấy điểm reranker.
        Tùy thuộc vào version Ollama của công ty, API có thể là /api/generate hoặc /v1/rerank.
        Ở đây dùng fallback prompt zero-shot nếu model là dạng text generation.
        """
        url = f"{OLLAMA_BASE_URL}/api/generate"
        prompt = f"Given the query: '{query}', rate the relevance of the following document on a scale of 0.0 to 1.0. ONLY output the float number and nothing else.\nDocument: {document}"
        
        payload = {
            "model": RERANKER_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0
            }
        }
        try:
            response = requests.post(url, json=payload, timeout=5)
            response.raise_for_status()
            res_json = response.json()
            score_str = res_json.get("response", "0.0").strip()
            return float(score_str)
        except Exception as e:
            return 0.0

    def query(self, query: str):
        # Tạo vector truy vấn
        dense_vec = self.dense_embedder.embed_query(query)
        sparse_gen = list(self.sparse_embedder.embed([query]))[0]
        sparse_vec = {
            "indices": sparse_gen.indices.tolist(),
            "values": sparse_gen.values.tolist()
        }

        # Truy vấn Qdrant bằng Hybrid Search thông qua prefetch
        # Tìm TOP_K_RETRIEVE chunks
        res = self.client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                Prefetch(
                    query=dense_vec,
                    using="dense",
                    limit=TOP_K_RETRIEVE,
                ),
                Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    limit=TOP_K_RETRIEVE,
                ),
            ],
            query=dense_vec, # Final fusion requires a main vector or RRF
            using="dense",
            limit=TOP_K_RETRIEVE,
            with_payload=True
        )

        all_points = res.points
        
        # Reranking stage with BGE Reranker
        reranked_results = []
        for point in all_points:
            content = point.payload.get("page_content", "")
            metadata = point.payload.get("metadata", {})
            score = self._call_ollama_reranker(query, content)
            
            reranked_results.append({
                "content": content,
                "metadata": metadata,
                "hybrid_score": point.score,
                "rerank_score": score
            })

        # Sort theo rerank score
        reranked_results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked_results[:TOP_K_RERANK]
