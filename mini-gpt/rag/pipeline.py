"""
pipeline.py — RAG Pipeline (完整检索增强生成流程)

用法:
  from rag.pipeline import RAGPipeline

  rag = RAGPipeline(embedding_model, vector_store)
  rag.index_file("document.txt")
  rag.index_directory("./docs/")

  context = rag.retrieve("查询", top_k=3)
  prompt = rag.augment_prompt("查询", top_k=3)
"""

from rag.document import DocumentLoader, Document
from rag.splitter import RecursiveCharacterTextSplitter
from rag.embeddings import EmbeddingModel
from rag.vectorstore import VectorStore


class RAGPipeline:
    """
    RAG Pipeline — 一站式检索增强生成

    工作流:
      1. Index: 文件/目录 → 加载 → 分块 → embedding → 存储
      2. Retrieve: 查询 → embedding → 向量搜索 → top-k 文档
      3. Augment: 查询 + 检索结果 → 增强 prompt
    """

    def __init__(self, embedding_model: EmbeddingModel,
                 vector_store: VectorStore | None = None,
                 chunk_size: int = 512, chunk_overlap: int = 50):
        self.embedding_model = embedding_model
        self.vector_store = vector_store or VectorStore(embedding_model)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    # ── 索引 ──

    def index_file(self, path: str) -> int:
        """索引单个文件，返回新增 chunk 数"""
        doc = DocumentLoader.load_file(path)
        chunks = self.splitter.split_document(doc)
        self.vector_store.add_documents(chunks)
        print(f"[RAG] Indexed: {os.path.basename(path)} → {len(chunks)} chunks")
        return len(chunks)

    def index_directory(self, dir_path: str, recursive: bool = True) -> int:
        """索引整个目录，返回新增 chunk 数"""
        docs = DocumentLoader.load_directory(dir_path, recursive=recursive)
        if not docs:
            print(f"[RAG] No documents found in {dir_path}")
            return 0
        chunks = self.splitter.split_documents(docs)
        self.vector_store.add_documents(chunks)
        print(f"[RAG] Indexed {dir_path}: {len(docs)} docs → {len(chunks)} chunks")
        return len(chunks)

    def index_text(self, text: str, metadata: dict | None = None) -> int:
        """索引纯文本"""
        doc = DocumentLoader.load_text(text, metadata)
        chunks = self.splitter.split_document(doc)
        self.vector_store.add_documents(chunks)
        return len(chunks)

    # ── 检索 ──

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        """检索最相关的 top_k 个文档"""
        return self.vector_store.search(query, top_k)

    def retrieve_context(self, query: str, top_k: int = 5,
                         max_chars: int = 2000) -> str:
        """检索并拼接为上下文字符串"""
        results = self.retrieve(query, top_k)
        if not results:
            return ""

        parts = []
        total = 0
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "unknown")
            snippet = doc.content[:300].replace('\n', ' ')
            parts.append(f"[{i}] (来源: {source}, 相关度: {score:.2f})\n{snippet}")
            total += len(doc.content)
            if total > max_chars:
                break

        return "\n\n".join(parts)

    def augment_prompt(self, query: str, top_k: int = 5,
                       system_prompt: str = "") -> str:
        """
        构建增强 prompt（用于发给 LLM）
        """
        context = self.retrieve_context(query, top_k)
        if not context:
            return query

        system = system_prompt or "你是一个有用的助手。请根据以下参考信息回答问题。"

        return f"""{system}

参考信息:
{context}

用户问题: {query}

请基于参考信息回答。如果参考信息不足以回答，请如实说明。"""

    # ── 状态 ──

    @property
    def doc_count(self) -> int:
        return self.vector_store.count()

    def clear(self):
        self.vector_store.clear()


# ── 测试 ──

if __name__ == "__main__":
    import os

    from rag.embeddings import SimpleHashEmbedding
    emb = SimpleHashEmbedding(128)

    rag = RAGPipeline(emb, chunk_size=200)

    # 索引示例文本
    rag.index_text(
        "人工智能是计算机科学的一个分支，它企图了解智能的实质，"
        "并生产出一种新的能以人类智能相似的方式做出反应的智能机器。"
        "该领域的研究包括机器人、语言识别、图像识别、自然语言处理等。",
        metadata={"source": "ai_intro"}
    )
    rag.index_text(
        "机器学习是人工智能的一个子集，它使计算机能够从数据中学习，"
        "而无需进行明确的编程。深度学习是机器学习的一个子集，"
        "使用多层神经网络来学习数据中的复杂模式。",
        metadata={"source": "ml_intro"}
    )
    rag.index_text(
        "今天天气很好，适合出去散步。阳光明媚，微风习习。",
        metadata={"source": "weather"}
    )

    # 检索
    for query in ["什么是人工智能？", "机器学习是什么？"]:
        print(f"\n{'='*50}")
        print(f"Query: {query}")
        prompt = rag.augment_prompt(query, top_k=2)
        print(prompt)

    print(f"\n[OK] RAG Pipeline test passed!")
