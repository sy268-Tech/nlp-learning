"""
document.py — 文档加载器

支持: .txt, .md, .pdf (需要 PyPDF2)
"""

import os
from dataclasses import dataclass, field


@dataclass
class Document:
    """一个文档"""
    content: str
    metadata: dict = field(default_factory=dict)


class DocumentLoader:
    """加载各种格式的文档"""

    @staticmethod
    def load_file(path: str) -> Document:
        """自动检测格式加载文件"""
        ext = os.path.splitext(path)[1].lower()
        if ext in ('.txt', '.md', '.py', '.json', '.yaml', '.yml', '.csv'):
            return DocumentLoader._load_text(path)
        elif ext == '.pdf':
            return DocumentLoader._load_pdf(path)
        else:
            # 默认按文本处理
            return DocumentLoader._load_text(path)

    @staticmethod
    def load_directory(dir_path: str, recursive: bool = True,
                       extensions: list[str] | None = None) -> list[Document]:
        """批量加载目录下的文档"""
        if extensions is None:
            extensions = ['.txt', '.md', '.py', '.pdf', '.json', '.yaml']

        docs = []
        for root, dirs, files in os.walk(dir_path):
            for fname in files:
                if any(fname.lower().endswith(ext) for ext in extensions):
                    try:
                        doc = DocumentLoader.load_file(os.path.join(root, fname))
                        docs.append(doc)
                    except Exception as e:
                        print(f"  [WARN] Skipping {fname}: {e}")
            if not recursive:
                break
        return docs

    @staticmethod
    def load_text(text: str, metadata: dict | None = None) -> Document:
        """从字符串创建文档"""
        return Document(content=text, metadata=metadata or {})

    # ── 内部方法 ──

    @staticmethod
    def _load_text(path: str) -> Document:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
        return Document(
            content=content,
            metadata={"source": path, "type": os.path.splitext(path)[1]}
        )

    @staticmethod
    def _load_pdf(path: str) -> Document:
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(path)
            content = "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise ImportError("需要 PyPDF2: pip install PyPDF2")
        return Document(
            content=content,
            metadata={"source": path, "type": ".pdf"}
        )


# ── 测试 ──

if __name__ == "__main__":
    # 测试文本加载
    doc = DocumentLoader.load_text("Hello world! This is a test document. " * 20)
    print(f"Text doc: {len(doc.content)} chars")
    print(f"Sample: {doc.content[:80]}...")
    print(f"Metadata: {doc.metadata}")
    print("[OK] DocumentLoader test passed!")
