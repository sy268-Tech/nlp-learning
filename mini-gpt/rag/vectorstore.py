"""
vectorstore.py — 向量数据库封装 (ChromaDB)

用法:
  from rag.vectorstore import VectorStore
  from rag.embeddings import SimpleHashEmbedding

  emb = SimpleHashEmbedding(128)
  store = VectorStore(emb)
  store.add_documents(docs)
  results = store.search("查询文本", top_k=5)
"""

import os
import json
import numpy as np
from rag.document import Document


class VectorStore:
    """
    向量数据库

    支持两种后端:
      - chroma:   ChromaDB (持久化, 推荐) — 需要: pip install chromadb
      - memory:   内存 (临时, 零依赖)
    """

    def __init__(self, embedding_model, backend: str = "memory",
                 persist_dir: str | None = None):
        self.embedding_model = embedding_model
        self.backend = backend
        self._docs: list[Document] = []
        self._embeddings: np.ndarray | None = None

        if backend == "chroma":
            self._init_chroma(persist_dir)

    def _init_chroma(self, persist_dir: str):
        try:
            import chromadb
            self._chroma_client = chromadb.Client(
                chromadb.config.Settings(
                    chroma_db_impl="duckdb+parquet",
                    persist_directory=persist_dir or "./chroma_db",
                    anonymized_telemetry=False,
                )
            )
            self._collection = self._chroma_client.get_or_create_collection(
                name="minigpt_docs"
            )
        except ImportError:
            print("[WARN] chromadb not installed, falling back to memory backend")
            self.backend = "memory"

    def add_documents(self, documents: list[Document]):
        """将文档添加到向量数据库"""
        if not documents:
            return

        texts = [doc.content for doc in documents]
        vectors = self.embedding_model.embed(texts)

        if self.backend == "chroma":
            metadatas = [doc.metadata for doc in documents]
            ids = [f"doc_{i}" for i in range(
                self._collection.count(),
                self._collection.count() + len(documents)
            )]
            self._collection.add(
                embeddings=vectors.tolist(),
                documents=texts,
                metadatas=metadatas,
                ids=ids,
            )
        else:
            # memory backend
            self._docs.extend(documents)
            if self._embeddings is None:
                self._embeddings = vectors
            else:
                self._embeddings = np.vstack([self._embeddings, vectors])

    def search(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        """搜索最相关的 top_k 个文档，返回 (Document, score) 列表"""
        if self.backend == "chroma":
            return self._search_chroma(query, top_k)
        else:
            return self._search_memory(query, top_k)

    def _search_chroma(self, query: str, top_k: int) -> list[tuple[Document, float]]:
        query_vec = self.embedding_model.embed_query(query)
        results = self._collection.query(
            query_embeddings=[query_vec.tolist()],
            n_results=top_k,
        )
        docs = []
        if results['documents'] and results['documents'][0]:
            for i, text in enumerate(results['documents'][0]):
                meta = results['metadatas'][0][i] if results['metadatas'] else {}
                score = 1.0 - (results['distances'][0][i] if results['distances'] else 0)
                docs.append((Document(content=text, metadata=meta), score))
        return docs

    def _search_memory(self, query: str, top_k: int) -> list[tuple[Document, float]]:
        if self._embeddings is None or len(self._docs) == 0:
            return []

        query_vec = self.embedding_model.embed_query(query)
        # 余弦相似度 (已 L2 归一化时等价于点积)
        similarities = np.dot(self._embeddings, query_vec)
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append((self._docs[idx], float(similarities[idx])))
        return results

    def clear(self):
        """清空数据库"""
        self._docs = []
        self._embeddings = None
        if self.backend == "chroma" and hasattr(self, '_collection'):
            self._chroma_client.delete_collection("minigpt_docs")
            self._collection = self._chroma_client.get_or_create_collection(
                name="minigpt_docs"
            )

    def count(self) -> int:
        """返回文档数量"""
        if self.backend == "chroma":
            return self._collection.count()
        return len(self._docs)

    def save(self, path: str):
        """保存 memory backend 的数据到磁盘"""
        data = {
            "docs": [{"content": d.content, "metadata": d.metadata} for d in self._docs],
            "embeddings": self._embeddings.tolist() if self._embeddings is not None else None,
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[OK] Vector store saved to {path} ({len(self._docs)} docs)")

    def load(self, path: str):
        """从磁盘加载 memory backend 数据"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self._docs = [Document(content=d["content"], metadata=d["metadata"])
                      for d in data["docs"]]
        if data["embeddings"]:
            self._embeddings = np.array(data["embeddings"])
        print(f"[OK] Vector store loaded from {path} ({len(self._docs)} docs)")


# ── 测试 ──

if __name__ == "__main__":
    from rag.embeddings import SimpleHashEmbedding
    from rag.splitter import RecursiveCharacterTextSplitter
    from rag.document import DocumentLoader

    emb = SimpleHashEmbedding(128)
    store = VectorStore(emb, backend="memory")

    # 添加一些文档
    docs = [
        DocumentLoader.load_text("人工智能是计算机科学的一个分支。"),
        DocumentLoader.load_text("机器学习让计算机从数据中学习。"),
        DocumentLoader.load_text("今天天气真好，适合出去散步。"),
        DocumentLoader.load_text("深度神经网络有很多层。"),
    ]
    chunks = RecursiveCharacterTextSplitter(chunk_size=100).split_documents(docs)
    store.add_documents(chunks)

    # 搜索
    for query in ["什么是人工智能？", "今天天气怎么样"]:
        results = store.search(query, top_k=2)
        print(f"\nQuery: {query}")
        for doc, score in results:
            print(f"  [{score:.3f}] {doc.content[:60]}...")

    print("\n[OK] VectorStore test passed!")
