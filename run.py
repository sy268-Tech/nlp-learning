"""
PyCharm 运行入口 — 直接右键 Run 即可

在 PyCharm 中：
  1. 打开 nlp-learning 目录作为项目根目录
  2. 右键 run.py → Run 'run'
  3. 或在 Python Console 里:
       from run import load, generate_text
       model, encode, decode = load()
       generate_text(model, encode, decode, "Hello!")

环境要求:
  - Python 解释器: F:/cluade/nlp-learning/venv/Scripts/python.exe
  - Working Directory: F:/cluade/nlp-learning
"""

import os
import sys

# 确保 mini-gpt 目录在 path 里
BASE = os.path.dirname(os.path.abspath(__file__))
MINI_GPT = os.path.join(BASE, 'mini-gpt')
if MINI_GPT not in sys.path:
    sys.path.insert(0, MINI_GPT)

from run import load, generate_text  # noqa: E402

# ═════════════════════════════════════════════════════════════
# 直接在 PyCharm 运行 = 交互模式
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  MiniGPT — PyCharm Run")
    print(f"  Working dir: {BASE}")
    print(f"  Source dir:  {MINI_GPT}")
    print("=" * 55)

    # 加载模型
    model, encode, decode = load()

    print("\n  输入 prompt 生成文本")
    print("  命令: /quit  /temp=0.9  /topk=50  /len=200")
    print("=" * 55)

    temperature, top_k, max_tokens = 0.8, 40, 150

    while True:
        try:
            user = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user:
            continue
        if user == '/quit':
            break
        if user.startswith('/temp='):
            temperature = float(user.split('=')[1])
            print(f"  temp = {temperature}")
            continue
        if user.startswith('/topk='):
            top_k = int(user.split('=')[1])
            print(f"  top_k = {top_k}")
            continue
        if user.startswith('/len='):
            max_tokens = int(user.split('=')[1])
            print(f"  max_tokens = {max_tokens}")
            continue

        generate_text(model, encode, decode, user,
                      max_tokens=max_tokens, temperature=temperature,
                      top_k=top_k)
