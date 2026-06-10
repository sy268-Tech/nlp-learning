"""
rag/ — Retrieval-Augmented Generation
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Document loading → chunk splitting → embedding → vector store → retrieval → context injection
"""

from rag.document import DocumentLoader
from rag.splitter import RecursiveCharacterTextSplitter
from rag.embeddings import EmbeddingModel, LocalEmbeddingModel
from rag.vectorstore import VectorStore
from rag.pipeline import RAGPipeline
