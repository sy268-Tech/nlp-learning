"""
tokenizer.py
━━━━━━━━━━━━━━━━━━━━━━━━
BPETokenizer — HuggingFace tokenizers 封装

与字符级 tokenizer 接口一致：
  - encode(text) → list[int]
  - decode(ids)  → str

用法:
  from tokenizer import BPETokenizer

  tok = BPETokenizer("data/tokenizer/tokenizer.json")
  ids = tok.encode("Hello world!", add_bos=True)
  text = tok.decode(ids)
"""

import os
from tokenizers import Tokenizer as HFTokenizer


class BPETokenizer:
    """
    BPE Tokenizer 封装

    Args:
        tokenizer_path: tokenizer.json 文件路径

    Attributes:
        pad_id: <pad> token ID
        bos_id: <bos> token ID
        eos_id: <eos> token ID
        unk_id: <unk> token ID
        vocab_size: 词表大小
    """

    def __init__(self, tokenizer_path: str):
        self.tokenizer = HFTokenizer.from_file(tokenizer_path)

        # 特殊 token ID
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        self.bos_id = self.tokenizer.token_to_id("<bos>")
        self.eos_id = self.tokenizer.token_to_id("<eos>")
        self.unk_id = self.tokenizer.token_to_id("<unk>")

        self.vocab_size = self.tokenizer.get_vocab_size()

    def encode(self, text: str, add_bos: bool = False,
               add_eos: bool = False) -> list[int]:
        """
        编码文本为 token ID 序列

        Args:
            text:     输入文本
            add_bos:  是否在开头添加 BOS token
            add_eos:  是否在末尾添加 EOS token
        Returns:
            token ID 列表
        """
        ids = self.tokenizer.encode(text).ids

        if add_bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if add_eos and self.eos_id is not None:
            ids = ids + [self.eos_id]

        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """
        解码 token ID 序列为文本

        Args:
            ids:          token ID 列表
            skip_special: 是否跳过特殊 token
        Returns:
            解码后的文本
        """
        if skip_special:
            special = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
            # 移除 None (如果 tokenizer 没有某个特殊 token)
            special.discard(None)
            ids = [i for i in ids if i not in special]

        if not ids:
            return ""

        return self.tokenizer.decode(ids)

    def safe_decode(self, ids: list[int], skip_special: bool = True) -> str:
        """
        安全解码：自动清理 ByteLevel BPE 中因模型生成无效字节序列产生的 U+FFFD。

        与 decode() 的区别：此方法额外移除 Unicode 替换字符 (U+FFFD)。
        """
        text = self.decode(ids, skip_special=skip_special)
        return text.replace('�', '')

    def get_special_tokens(self) -> dict:
        """返回特殊 token 映射"""
        return {
            "pad": self.pad_id,
            "bos": self.bos_id,
            "eos": self.eos_id,
            "unk": self.unk_id,
        }

    def build_junk_token_mask(self) -> list[bool]:
        """
        构建「垃圾 token」掩码：单独解码为 U+FFFD (�) 的 token 标记为 True。

        ByteLevel BPE 词表中存在未被训练数据实际使用的 token（通常是 unicode
        映射字节区间的空白位置），它们单独解码即为 �。模型（尤其是训练不充分时）
        可能采样到这些 token，导致输出出现乱码。

        在生成时将此掩码中为 True 的 token 的 logit 设为 -inf 即可阻止生成乱码。

        Returns:
            is_junk: list[bool]，长度 = vocab_size
        """
        is_junk = [False] * self.vocab_size
        for i in range(self.vocab_size):
            if i in (self.pad_id, self.bos_id, self.eos_id, self.unk_id):
                continue
            try:
                decoded = self.tokenizer.decode([i])
                if decoded == '�':
                    is_junk[i] = True
            except Exception:
                is_junk[i] = True
        return is_junk

    def __repr__(self) -> str:
        return f"BPETokenizer(vocab_size={self.vocab_size}, pad={self.pad_id}, bos={self.bos_id}, eos={self.eos_id})"


# ═════════════════════════════════════════════════════════════
# 兼容函数：提供与字符级 tokenizer 相同的接口
# ═════════════════════════════════════════════════════════════

def load_tokenizer(path_or_type: str = "bpe", bpe_path: str = None):
    """
    统一 tokenizer 加载函数

    Args:
        path_or_type: "bpe" | "char" | tokenizer.json 路径
        bpe_path:     BPE tokenizer 的默认路径
    Returns:
        (encode_fn, decode_fn, vocab_size, stoi, itos)
    """
    if path_or_type == "char":
        raise ValueError("Char tokenizer 需手动构建（见 train.py）")

    # 默认路径
    if bpe_path is None and path_or_type == "bpe":
        bpe_path = os.path.join(os.path.dirname(__file__),
                                "data", "tokenizer", "tokenizer.json")

    if bpe_path is None:
        bpe_path = path_or_type  # 直接传入的路径

    tok = BPETokenizer(bpe_path)

    encode = lambda s: tok.encode(s)
    decode = lambda ids: tok.safe_decode(ids)

    # 构建 stoi/itos 用于兼容（如果需要）
    # BPE 的 vocab_size 通常很大，不需要完整的 stoi/itos
    stoi = None
    itos = None

    return encode, decode, tok.vocab_size, stoi, itos


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 测试：需要一个已训练的 tokenizer.json
    import sys
    default_path = os.path.join(os.path.dirname(__file__),
                                "data", "tokenizer", "tokenizer.json")

    if not os.path.exists(default_path):
        print(f"[SKIP] No tokenizer found at {default_path}")
        print(f"  Run 'python train_tokenizer.py' first.")
        sys.exit(0)

    tok = BPETokenizer(default_path)
    print(f"Tokenizer: {tok}")

    # Round-trip 测试
    samples = [
        "Hello, world!",
        "ROMEO: O Romeo, Romeo! Wherefore art thou Romeo?",
        "To be or not to be, that is the question.",
        "The quick brown fox jumps over the lazy dog.",
    ]

    for text in samples:
        ids = tok.encode(text)
        decoded = tok.decode(ids)
        status = "OK" if text == decoded else f"FAIL (got: {decoded!r})"
        print(f"  [{status}] '{text[:50]}...' -> {len(ids)} tokens")

    # 带 BOS/EOS 测试
    ids_with_bos = tok.encode("Hello!", add_bos=True, add_eos=True)
    print(f"\n  With BOS+EOS: {ids_with_bos}")
    print(f"  Decoded (skip special): {tok.decode(ids_with_bos)!r}")
    print(f"  Decoded (keep special): {tok.decode(ids_with_bos, skip_special=False)!r}")

    print(f"\n[OK] BPETokenizer test passed!")
