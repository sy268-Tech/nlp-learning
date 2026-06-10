"""
agent.py — ReAct Agent (Thought → Action → Observation 循环)

原理:
  ReAct = Reasoning + Acting
  Agent 在思考和行动之间交替:
    1. Thought: 思考当前情况
    2. Action:  调用工具 (如果需要)
    3. Observation: 观察工具结果
    4. 重复直到得出最终答案

用法:
  from agent import Agent
  from tools import ToolRegistry

  registry = ToolRegistry()
  registry.register_builtin()

  agent = Agent(model, encode, decode, registry)
  answer = agent.run("帮我计算 123 * 456 等于多少？")
"""

import json
import re
import torch
import torch.nn.functional as F

from tools import ToolRegistry, parse_tool_call


class Agent:
    """
    ReAct Agent

    循环: Thought → Action → Observation → ... → Final Answer

    使用工具:
      - 模型输出 JSON tool call → 解析 → 执行 → 将结果注入对话 → 继续生成
    """

    MAX_STEPS = 10  # 最多执行步数，防止死循环

    def __init__(self, model, encode, decode, tool_registry: ToolRegistry,
                 device: str = "cpu"):
        self.model = model
        self.encode = encode
        self.decode = decode
        self.tools = tool_registry
        self.device = device

    def run(self, user_query: str, system_prompt: str = "",
            temperature: float = 0.7, top_k: int = 40,
            max_tokens: int = 500) -> str:
        """
        运行 Agent 并返回最终答案

        Args:
            user_query: 用户问题
            system_prompt: 系统提示（可选）
            temperature, top_k, max_tokens: 生成参数

        Returns:
            Agent 的最终答案
        """
        if not system_prompt:
            system_prompt = (
                "你是一个智能助手，可以使用工具来解决问题。"
                "请逐步思考，必要时使用工具，最后给出完整答案。"
            )

        # 构建初始 prompt
        tools_text = self.tools.get_tools_prompt()
        prompt = f"""系统: {system_prompt}

{tools_text}

用户: {user_query}

助手:"""

        # 运行 ReAct 循环
        conversation = [("user", user_query)]
        steps = 0

        while steps < self.MAX_STEPS:
            steps += 1

            # 生成
            response = self._generate(prompt, temperature, top_k, max_tokens)

            # 尝试解析工具调用
            parsed = parse_tool_call(response)
            if parsed is None:
                # 无工具调用 → 最终答案
                return response

            tool_name, arguments = parsed

            # 执行工具
            observation = self.tools.execute(tool_name, arguments)

            # 将工具结果注入对话，继续
            prompt += response + "\n"
            prompt += f"观察结果: {observation}\n"
            prompt += "助手:"

            conversation.append(("assistant", response))
            conversation.append(("system", f"[工具 {tool_name} 返回]: {observation}"))

        return "已达到最大步数限制，但我还没找到答案。请尝试简化问题。"

    def run_stream(self, user_query: str, system_prompt: str = "",
                   temperature: float = 0.7, top_k: int = 40,
                   max_tokens: int = 500):
        """
        流式运行 Agent（生成器）

        Yields:
            (type, content) — type 可以是 "thought", "action", "observation", "answer"
        """
        if not system_prompt:
            system_prompt = "你是一个智能助手，可以使用工具来解决问题。"

        tools_text = self.tools.get_tools_prompt()
        prompt = f"""系统: {system_prompt}

{tools_text}

用户: {user_query}

助手:"""

        steps = 0
        while steps < self.MAX_STEPS:
            steps += 1

            response = self._generate(prompt, temperature, top_k, max_tokens)

            parsed = parse_tool_call(response)
            if parsed is None:
                yield ("answer", response)
                return

            tool_name, arguments = parsed
            yield ("thought", response)
            yield ("action", f"调用工具: {tool_name}({json.dumps(arguments, ensure_ascii=False)})")

            observation = self.tools.execute(tool_name, arguments)
            yield ("observation", observation)

            prompt += response + "\n"
            prompt += f"观察结果: {observation}\n"
            prompt += "助手:"

        yield ("answer", "已达到最大步数限制。")

    def _generate(self, prompt: str, temperature: float,
                  top_k: int, max_tokens: int) -> str:
        """生成文本（非流式）"""
        ids = torch.tensor([self.encode(prompt)], dtype=torch.long,
                          device=self.device)

        # 截断过长 prompt
        if ids.size(1) > self.model.config.block_size:
            ids = ids[:, -self.model.config.block_size:]

        self.model.clear_kv_cache()
        out_ids = self.model.generate(
            ids, max_new_tokens=max_tokens,
            temperature=temperature, top_k=top_k,
            use_cache=True
        )

        # 只返回新生成的部分
        prompt_len = ids.size(1)
        new_ids = out_ids[0, prompt_len:].tolist()
        return self.decode(new_ids)


# ═════════════════════════════════════════════════════════════
# 测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from tools import ToolRegistry

    print("=" * 60)
    print("  Agent Module Test")
    print("=" * 60)

    # 无模型测试（验证工具解析和执行逻辑）
    registry = ToolRegistry()
    registry.register_builtin()

    # 测试工具执行链
    print("\nTool execution chain test:")

    # 模拟 calculator
    result = registry.execute("calculator", {"expression": "123 * 456"})
    print(f"  calculator(123*456) → {result}")

    # 模拟 datetime
    result = registry.execute("datetime", {"format": "full"})
    print(f"  datetime → {result}")

    # 测试 parse_tool_call
    print("\nTool call parsing test:")
    test_output = '我需要计算一下。\n```json\n{"tool": "calculator", "arguments": {"expression": "2 ** 10"}}\n```'
    name, args = parse_tool_call(test_output)
    print(f"  LLM output: {test_output[:50]}...")
    print(f"  Parsed: tool={name}, args={args}")
    if name:
        result = registry.execute(name, args)
        print(f"  Result: {result}")

    print(f"\n[OK] Agent module test passed!")
    print(f"[INFO] 完整 Agent 需要加载训练的模型。")
    print(f"  示例: agent = Agent(model, encode, decode, registry)")
    print(f"  answer = agent.run('计算 123 * 456')")
