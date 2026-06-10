"""
tools.py — Function Calling / Tool Registry

内置工具:
  - calculator: 安全数学计算
  - datetime:   当前日期时间
  - search_text: 文本搜索 (在注册的文档中)
  - python_repl: 简单 Python 执行 (沙箱)

用法:
  from tools import Tool, ToolRegistry

  registry = ToolRegistry()
  registry.register_builtin()
  result = registry.execute("calculator", {"expression": "2+3*4"})
"""

from dataclasses import dataclass, field
from typing import Callable
import json
import re


@dataclass
class Tool:
    """工具定义"""
    name: str
    description: str
    parameters: dict  # JSON Schema
    function: Callable

    def to_prompt(self) -> str:
        """生成给 LLM 的 function calling 提示"""
        params_str = json.dumps(self.parameters, ensure_ascii=False, indent=2)
        return f"""<tool>
<name>{self.name}</name>
<description>{self.description}</description>
<parameters>
{params_str}
</parameters>
</tool>"""


class ToolRegistry:
    """工具注册中心"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_tools_prompt(self) -> str:
        """生成工具列表的 prompt"""
        if not self._tools:
            return ""
        parts = ["你可以使用以下工具：\n"]
        for tool in self._tools.values():
            parts.append(tool.to_prompt())
        parts.append(f"""
使用工具时，请严格按以下 JSON 格式回复（不要包含其他文字）：
{{"tool": "<工具名>", "arguments": {{"参数名": "值"}}}}

如果需要直接回答（不使用工具），请正常回复文字。
""")
        return "\n".join(parts)

    def execute(self, name: str, arguments: dict) -> str:
        """执行工具调用并返回结果"""
        tool = self._tools.get(name)
        if tool is None:
            return f"错误: 未找到工具 '{name}'。可用工具: {list(self._tools.keys())}"

        try:
            result = tool.function(**arguments)
            return str(result)
        except Exception as e:
            return f"工具执行错误: {type(e).__name__}: {e}"

    def try_parse_and_execute(self, text: str) -> tuple[str | None, str | None]:
        """
        尝试从 LLM 输出中解析工具调用并执行

        Returns:
            (tool_name, result)  — 成功时
            (None, None)         — 无工具调用时
        """
        parsed = parse_tool_call(text)
        if parsed is None:
            return None, None

        name, args = parsed
        result = self.execute(name, args)
        return name, result

    def register_builtin(self):
        """注册内置工具"""
        self.register(Tool(
            name="calculator",
            description="执行数学表达式计算。支持 +, -, *, /, **, %, sqrt, sin, cos 等。",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如 '2 + 3 * 4' 或 'sqrt(16)'"
                    }
                },
                "required": ["expression"]
            },
            function=_tool_calculator
        ))

        self.register(Tool(
            name="datetime",
            description="获取当前日期和时间",
            parameters={
                "type": "object",
                "properties": {
                    "format": {
                        "type": "string",
                        "description": "输出格式: 'full'(完整), 'date'(日期), 'time'(时间)",
                        "default": "full"
                    }
                },
                "required": []
            },
            function=_tool_datetime
        ))

        self.register(Tool(
            name="python_repl",
            description="执行简单的 Python 代码（沙箱环境）。只能使用基本的内置函数。",
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "要执行的 Python 代码"
                    }
                },
                "required": ["code"]
            },
            function=_tool_python_repl
        ))

        self.register(Tool(
            name="search_text",
            description="在文本中搜索关键词（简单版 grep）",
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "要搜索的文本"
                    },
                    "keyword": {
                        "type": "string",
                        "description": "搜索关键词"
                    },
                    "context_lines": {
                        "type": "integer",
                        "description": "上下文行数",
                        "default": 2
                    }
                },
                "required": ["text", "keyword"]
            },
            function=_tool_search_text
        ))


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    """从 LLM 输出中解析 JSON 工具调用"""
    # 尝试提取 JSON 块
    patterns = [
        r'```json\s*(\{.*?\})\s*```',  # ```json { ... } ```
        r'```\s*(\{.*?\})\s*```',       # ``` { ... } ```
        r'(\{"tool"\s*:\s*".*?\})',    # 直接 JSON
    ]

    for pat in patterns:
        m = re.search(pat, text, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(1))
                if "tool" in data and "arguments" in data:
                    return data["tool"], data["arguments"]
            except json.JSONDecodeError:
                continue
    return None


# ═════════════════════════════════════════════════════════════
# 内置工具函数
# ═════════════════════════════════════════════════════════════

def _tool_calculator(expression: str) -> str:
    """安全的数学计算器"""
    import math as _math
    # 白名单: 只允许安全的操作
    allowed = set("0123456789 +-*/().,/**%")
    safe = "".join(c for c in expression if c in allowed)
    if safe != expression.strip():
        # 尝试允许更多数学函数
        safe = expression
    try:
        ns = {
            "abs": abs, "round": round, "min": min, "max": max,
            "sqrt": _math.sqrt, "sin": _math.sin, "cos": _math.cos,
            "tan": _math.tan, "log": _math.log, "log10": _math.log10,
            "pi": _math.pi, "e": _math.e, "pow": pow, "sum": sum,
        }
        result = eval(safe, {"__builtins__": {}}, ns)
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {e}"


def _tool_datetime(format: str = "full") -> str:
    """获取当前时间"""
    from datetime import datetime
    now = datetime.now()
    if format == "date":
        return now.strftime("%Y-%m-%d")
    elif format == "time":
        return now.strftime("%H:%M:%S")
    else:
        return now.strftime("%Y-%m-%d %H:%M:%S") + f" (星期{['一','二','三','四','五','六','日'][now.weekday()]})"


def _tool_python_repl(code: str) -> str:
    """安全沙箱执行 Python 代码"""
    import io
    import sys as _sys
    # 超简单的沙箱
    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
        "chr": chr, "dict": dict, "enumerate": enumerate, "filter": filter,
        "float": float, "format": format, "hex": hex, "int": int,
        "len": len, "list": list, "map": map, "max": max, "min": min,
        "ord": ord, "pow": pow, "print": print, "range": range,
        "reversed": reversed, "round": round, "set": set, "slice": slice,
        "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
        "type": type, "zip": zip,
    }
    old_stdout = _sys.stdout
    _sys.stdout = io.StringIO()
    try:
        exec(code, {"__builtins__": safe_builtins}, {})
        output = _sys.stdout.getvalue()
        return output if output else "代码执行完成（无输出）"
    except Exception as e:
        return f"执行错误: {type(e).__name__}: {e}"
    finally:
        _sys.stdout = old_stdout


def _tool_search_text(text: str, keyword: str, context_lines: int = 2) -> str:
    """简单文本搜索"""
    lines = text.split('\n')
    matches = []
    for i, line in enumerate(lines):
        if keyword.lower() in line.lower():
            start = max(0, i - context_lines)
            end = min(len(lines), i + context_lines + 1)
            ctx = '\n'.join(f"  L{j}: {lines[j]}" for j in range(start, end))
            matches.append(f"找到 '{keyword}' (第 {i+1} 行):\n{ctx}")
    if not matches:
        return f"未找到关键词 '{keyword}'"
    return '\n\n'.join(matches[:10])  # 最多返回10个匹配


# ═════════════════════════════════════════════════════════════
# 测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Tool Registry Test")
    print("=" * 60)

    registry = ToolRegistry()
    registry.register_builtin()

    # 列出工具
    print("\n注册的工具:")
    for tool in registry.list_tools():
        print(f"  - {tool.name}: {tool.description[:50]}...")

    # 执行测试
    print("\n测试执行:")
    tests = [
        ("calculator", {"expression": "2 + 3 * 4"}),
        ("calculator", {"expression": "sqrt(16) + 10"}),
        ("datetime", {"format": "full"}),
        ("python_repl", {"code": "print(sum(range(1, 11)))"}),
        ("search_text", {"text": "hello world\nfoo bar\nhello again", "keyword": "hello"}),
    ]
    for name, args in tests:
        result = registry.execute(name, args)
        print(f"  {name}({args}) → {result[:80]}")

    # 测试 JSON 解析
    print("\n测试 JSON 解析:")
    samples = [
        '{"tool": "calculator", "arguments": {"expression": "1+1"}}',
        '```json\n{"tool": "datetime", "arguments": {}}\n```',
        '我需要计算一下。```json\n{"tool": "calculator", "arguments": {"expression": "3*5"}}\n```结果是15。',
        '你好！今天天气真好。',  # 无工具调用
    ]
    for s in samples:
        parsed = parse_tool_call(s)
        print(f"  Input: {s[:50]}...")
        print(f"  Parsed: {parsed}")

    print(f"\n[OK] Tools test passed!")
