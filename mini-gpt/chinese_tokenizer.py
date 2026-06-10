"""
chinese_tokenizer.py
━━━━━━━━━━━━━━━━━━━━━━━━
jieba 中文分词 + BPE 混合分词器

中文处理流程:
  1. jieba 分词: "你好世界" → "你好 世界"
  2. BPE 编码:   "你好 世界" → token IDs

英文保持原样（BPE 直接编码）。

用法:
  from chinese_tokenizer import JiebaBPETokenizer

  tok = JiebaBPETokenizer("data/tokenizer/tokenizer.json")
  ids = tok.encode("你好世界！Hello world!")
  text = tok.decode(ids)
"""

import re
import jieba
from tokenizers import Tokenizer as HFTokenizer

# ═════════════════════════════════════════════════════════════
# 全局优化：预初始化 jieba + tokenizer 文件缓存
# ═════════════════════════════════════════════════════════════

# 在 import 时就触发 jieba 词典加载（避免首次对话 ~0.5s 延迟）
try:
    # 静默预加载 jieba 词典
    _old_stdout = None
    import sys as _sys
    import io as _io
    try:
        _old_stdout = _sys.stdout
        _sys.stdout = _io.StringIO()
    except Exception:
        pass
    list(jieba.cut("初始化"))
    if _old_stdout is not None:
        _sys.stdout = _old_stdout
    # 启用并行模式
    import multiprocessing as _mp
    jieba.enable_parallel(_mp.cpu_count())
except Exception:
    pass

# HFTokenizer 文件缓存（避免重复从磁盘加载）
_tokenizer_cache = {}


class JiebaBPETokenizer:
    """
    jieba 分词 + BPE 编码的混合分词器

    中文: jieba 分词 → 空格连接 → BPE 编码
    英文/数字: 直接 BPE 编码
    """

    def __init__(self, bpe_path: str):
        # 使用缓存避免重复加载 tokenizer 文件
        if bpe_path in _tokenizer_cache:
            self.tokenizer = _tokenizer_cache[bpe_path]
        else:
            self.tokenizer = HFTokenizer.from_file(bpe_path)
            _tokenizer_cache[bpe_path] = self.tokenizer

        self.pad_id = self.tokenizer.token_to_id("<pad>")
        self.bos_id = self.tokenizer.token_to_id("<bos>")
        self.eos_id = self.tokenizer.token_to_id("<eos>")
        self.unk_id = self.tokenizer.token_to_id("<unk>")

        self.vocab_size = self.tokenizer.get_vocab_size()

        # 添加自定义词典（可选）
        # jieba.add_word("自定义词")

        print(f"[OK] JiebaBPETokenizer: jieba + BPE({self.vocab_size})")

    def _preprocess_chinese(self, text: str) -> str:
        """
        预处理：对中文部分进行 jieba 分词

        策略:
          - 匹配中文字符序列 → jieba.cut → 空格连接
          - 非中文部分原样保留

        例子:
          "你好世界！Hello world!" → "你好 世界 ！Hello world!"
        """
        # 匹配连续的中文字符
        chinese_pattern = re.compile(r'[一-鿿㐀-䶿豈-﫿]+')

        def _cut_chinese(match):
            text = match.group(0)
            # jieba 精确模式分词
            words = jieba.cut(text, cut_all=False)
            return ' '.join(words)

        return chinese_pattern.sub(_cut_chinese, text)

    def encode(self, text: str, add_bos: bool = False,
               add_eos: bool = False) -> list[int]:
        """
        编码文本为 token ID 序列
        """
        # jieba 分词预处理
        processed = self._preprocess_chinese(text)

        # BPE 编码
        ids = self.tokenizer.encode(processed).ids

        if add_bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if add_eos and self.eos_id is not None:
            ids = ids + [self.eos_id]

        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """解码 token ID 序列为文本"""
        if skip_special:
            special = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
            special.discard(None)
            ids = [i for i in ids if i not in special]

        if not ids:
            return ""

        return self.tokenizer.decode(ids)

    def safe_decode(self, ids: list[int], skip_special: bool = True) -> str:
        """
        安全解码：自动清理 ByteLevel BPE 中因模型生成无效字节序列产生的 U+FFFD。
        """
        text = self.decode(ids, skip_special=skip_special)
        return text.replace('�', '')

    def get_special_tokens(self) -> dict:
        return {"pad": self.pad_id, "bos": self.bos_id,
                "eos": self.eos_id, "unk": self.unk_id}

    def build_junk_token_mask(self) -> list[bool]:
        """
        构建「垃圾 token」掩码：单独解码为 U+FFFD (�) 的 token 标记为 True。
        详见 tokenizer.py:BPETokenizer.build_junk_token_mask。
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

    def __repr__(self):
        return f"JiebaBPETokenizer(vocab={self.vocab_size}, pad={self.pad_id})"


# ═════════════════════════════════════════════════════════════
# 测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import os
    path = os.path.join(os.path.dirname(__file__),
                        "data", "tokenizer", "tokenizer.json")

    if not os.path.exists(path):
        print("[SKIP] No BPE tokenizer found. Run train_tokenizer.py first.")
        exit(0)

    tok = JiebaBPETokenizer(path)
    print(tok)

    tests = [
        "你好世界",
        "今天天气真好！我们去公园散步吧。",
        "Hello world! 你好世界！",
        "ROMEO: O Romeo, Romeo! Wherefore art thou Romeo?",
        "人工智能是计算机科学的一个分支，它企图了解智能的实质。",
    ]

    for text in tests:
        ids = tok.encode(text)
        dec = tok.decode(ids)
        ratio = len(ids) / len(text)
        print(f"  [{len(text)}字 → {len(ids)} tokens ({ratio:.1%})] {text[:50]}...")
        print(f"    解码: {dec[:60]}...")
        print()
