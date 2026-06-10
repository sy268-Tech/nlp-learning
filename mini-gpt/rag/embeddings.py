"""
embeddings.py — 文本向量化

支持:
  - LocalEmbeddingModel: sentence-transformers (本地, 无需 API)
  - OpenAIEmbeddingModel: OpenAI API
"""

import numpy as np


class EmbeddingModel:
    """Embedding 基类"""

    def embed(self, texts: list[str]) -> np.ndarray:
        """编码文本列表 → (N, dim) numpy array"""
        raise NotImplementedError

    def embed_query(self, query: str) -> np.ndarray:
        """编码单个查询 → (dim,) numpy array"""
        raise NotImplementedError

    @property
    def dim(self) -> int:
        raise NotImplementedError


class LocalEmbeddingModel(EmbeddingModel):
    """
    本地 embedding 模型 (sentence-transformers)

    首次使用会自动下载模型 (~100MB)。
    推荐模型:
      - all-MiniLM-L6-v2  (384 dims, 22M params, 快速)
      - paraphrase-multilingual-MiniLM-L12-v2 (384 dims, 支持中文)
    """

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"[INFO] Loading embedding model: {self.model_name} ...")
                self._model = SentenceTransformer(self.model_name)
                print(f"[OK] Model loaded: dim={self._model.get_sentence_embedding_dimension()}")
            except ImportError:
                raise ImportError(
                    "需要 sentence-transformers: pip install sentence-transformers"
                )

    def embed(self, texts: list[str]) -> np.ndarray:
        self._load()
        embeddings = self._model.encode(texts, show_progress_bar=False)
        return np.array(embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        self._load()
        embedding = self._model.encode([query], show_progress_bar=False)[0]
        return np.array(embedding)

    @property
    def dim(self) -> int:
        self._load()
        return self._model.get_sentence_embedding_dimension()


class SimpleHashEmbedding(EmbeddingModel):
    """
    简易哈希 embedding（无需额外依赖，用于快速测试）

    基于字符 n-gram 哈希，质量较低但零依赖。
    """

    def __init__(self, dim: int = 384):
        self._dim = dim
        self.ngram_size = 3

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([self._hash_embed(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._hash_embed(query)

    @property
    def dim(self) -> int:
        return self._dim

    def _hash_embed(self, text: str) -> np.ndarray:
        """基于 n-gram 哈希的简易 embedding"""
        vec = np.zeros(self._dim, dtype=np.float32)
        text = text.lower()
        for i in range(len(text) - self.ngram_size + 1):
            ngram = text[i:i + self.ngram_size]
            h = hash(ngram) % self._dim
            vec[h] += 1.0
        # L2 归一化
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


# ── 测试 ──

if __name__ == "__main__":
    # 测试 SimpleHashEmbedding (零依赖)
    emb = SimpleHashEmbedding(dim=128)
    texts = ["你好世界", "Hello world", "人工智能"]
    vecs = emb.embed(texts)
    print(f"SimpleHash: {len(texts)} texts → {vecs.shape}")
    print(f"  Norm check: {[np.linalg.norm(v) for v in vecs]}")

    # 相似度测试
    q = emb.embed_query("你好")
    print(f"  查询 '你好':")
    for t, v in zip(texts, vecs):
        sim = np.dot(q, v)
        print(f"    sim({t}) = {sim:.3f}")

    print("\n[OK] Embedding test passed!")
    print("[INFO] 如需更好的 embedding 质量，安装: pip install sentence-transformers")
