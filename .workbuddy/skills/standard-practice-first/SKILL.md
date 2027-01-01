---
name: standard-practice-first
description: 在 Agent_learning 学习项目里做实现、重构、优化架构或技术选型前，先联网搜索当前主流/标准做法（优先官方文档与官方示例），按标准实现并注明出处，避免自创复杂结构。This skill should be used when the user asks to design, implement, refactor, "优化架构", 加功能, choose an approach or library, or asks "标准做法是什么 / 主流怎么做" in the Agent_learning project (tool calling, agent loop, RAG, memory, evaluation), or whenever a proposed solution might be over-engineered.
agent_created: true
---

# Standard Practice First（先查标准，再动手）

## 何时使用

- 用户要求实现新功能、重构、优化架构、选型、或问“标准做法 / 主流怎么做”
- 要引入一个新概念（function calling、RAG 检索策略、memory 写入、评测…）
- 自己拿不准某个写法是否主流、是否值得拆结构时

## 流程（先搜后写）

1. 把需求翻成 1-2 条中英文搜索词（见下方模板），别直接凭记忆回答。
2. 用 WebSearch（lite，count≈5）搜索，来源优先级：
   - 官方文档 / 官方 cookbook（OpenAI、Anthropic、LangChain、DeepSeek、MCP 文档）
   - 主流开源项目的 README / 源码示例
   - 社区博客、教程（只作补充，不能单独作依据）
3. 至少两类来源互相印证后再下结论；把“标准做法”压成一句话并附链接。
4. 按标准实现，同时守住本项目风格：一个主题一个文件夹（`rag/`、`memory/`、`tool/` 各自自包含）；能单文件不拆包；能用标准库不引框架；和已有三个文件的写法保持一致。
5. 交付时讲清三件事：改了什么 / 依据哪个标准（带链接）/ 与之前的写法差在哪。

## 搜索词模板

- `OpenAI function calling python example tools json schema`
- `Anthropic tool use documentation`
- `LangGraph agent loop standard pattern` / `OpenAI Agents SDK function_tool`
- `RAG chunking best practice` / `retrieval evaluation metrics`
- `MCP server define tool documentation`
- 中文再补一条：`<主题> 官方文档 标准做法`

## “是否加戏”检查清单

- 官方示例几行能写完的东西，不要拆成包、装饰器、注册表、插件系统
- 新增的抽象（自创框架 / 基类 / 配置层）在官方文档里找得到对应吗？找不到就删
- 目录和命名能否与官方示例一一对应
- 测试只测行为（输入 → 结果），不测内部结构
- 学习项目标准：三五个文件能讲清楚就别再多

## 本项目已确认的标准（可复用，不必重复搜）

- Function calling 三步：普通函数 + `TOOLS`（JSON Schema 列表）+ `{名称: 函数}` 分发；循环回灌 `role="tool"`（OpenAI 文档；对应 `tool/tools.py` + `tool/minimal_agent.py`）
- 循环必须有 `max_steps` / 调用次数上限与超时（OpenAI 文档建议）
- 工具报错以可读字符串回传，让模型自己改参数重试
- 工具清单对模型可见、对用户不可见；`--verbose` 时才打印调用轨迹
- 搜索/抓网页：国内用 DeepSeek 官方 Search API（复用 `LLM_API_KEY`）比抓网页稳

## 反例（本项目真实踩过）

- 自造 `toolkit/` 包 + `@tool` 装饰器注册表 → 官方三步就够，已删
- 把工具清单打印到用户对话里 → 工具是模型的接口不是用户的菜单，已改

## 参考

- OpenAI Function calling：https://developers.openai.com/zh-Hans/api/docs/guides/function-calling
- OpenAI Cookbook《Orchestrating Agents》（`run_full_turn`、`tools_map`）：https://developers.openai.com/cookbook/examples/orchestrating_agents
- DeepSeek 网页搜索 API：https://api-docs.deepseek.com/guides/search
