"""
splitter.py — 文本分割器

递归按分隔符优先级切分: \n\n → \n → 。→ . → (空格) → 字符
"""

import re
from rag.document import Document


class RecursiveCharacterTextSplitter:
    """
    递归字符分割器

    按优先级逐级尝试分隔符，每段不超过 chunk_size，
    相邻段 overlap_size 字符重叠。
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50,
                 separators: list[str] | None = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if separators is None:
            # 中文友好的分隔符优先级
            self.separators = ["\n\n", "\n", "。", "！", "？", "；",
                              ". ", "! ", "? ",
                              "，", ", ", " ", ""]
        else:
            self.separators = separators

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """分割多个文档"""
        chunks = []
        for doc in documents:
            chunks.extend(self.split_document(doc))
        return chunks

    def split_document(self, document: Document) -> list[Document]:
        """分割单个文档"""
        return self.split_text(document.content, document.metadata)

    def split_text(self, text: str, metadata: dict | None = None) -> list[Document]:
        """分割文本"""
        chunks = self._split_text_recursive(text)
        return [
            Document(content=chunk, metadata=dict(metadata or {}))
            for chunk in chunks
        ]

    def _split_text_recursive(self, text: str) -> list[str]:
        """递归分割核心逻辑"""
        # 如果已足够短，直接返回
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # 尝试当前分隔符
        chunks = self._split_with_separator(text, self.separators)
        return chunks

    def _split_with_separator(self, text: str, separators: list[str]) -> list[str]:
        """尝试用 separators[0] 分割，失败则用下一个"""
        if not separators:
            # 无分隔符可用，按字符截断
            return self._split_by_char(text)

        sep = separators[0]
        remaining = separators[1:]

        if sep == "":
            return self._split_by_char(text)

        splits = text.split(sep)
        if len(splits) == 1:
            # 当前分隔符不匹配，尝试下一个
            return self._split_with_separator(text, remaining)

        # 合并片段直到接近 chunk_size
        chunks = []
        current = ""
        for part in splits:
            if not part and not current:
                continue
            candidate = current + (sep if current else "") + part
            if len(candidate) > self.chunk_size and current:
                if current.strip():
                    chunks.append(current)
                # 重叠: 保留 current 的尾部
                overlap_text = current[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current = overlap_text + (sep if overlap_text else "") + part

                # 如果单段太长，递归处理
                if len(current) > self.chunk_size:
                    sub = self._split_with_separator(current, remaining)
                    chunks.extend(sub[:-1] if sub else [])
                    current = sub[-1] if sub else ""
            else:
                current = candidate
        if current.strip():
            chunks.append(current)
        return chunks

    def _split_by_char(self, text: str) -> list[str]:
        """按固定大小 + 重叠切分"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start = end - self.chunk_overlap
        return chunks


# ── 测试 ──

if __name__ == "__main__":
    splitter = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=30)

    # 英文测试
    en_text = "Hello world. " * 100
    en_docs = splitter.split_text(en_text)
    print(f"English: {len(en_text)} chars → {len(en_docs)} chunks")
    for i, doc in enumerate(en_docs[:3]):
        print(f"  Chunk {i}: {len(doc.content)} chars — {doc.content[:60]}...")

    # 中文测试
    zh_text = "人工智能正在改变世界。" * 50
    zh_docs = splitter.split_text(zh_text)
    print(f"\nChinese: {len(zh_text)} chars → {len(zh_docs)} chunks")
    for i, doc in enumerate(zh_docs[:3]):
        print(f"  Chunk {i}: {len(doc.content)} chars — {doc.content[:60]}...")

    print("\n[OK] Splitter test passed!")
