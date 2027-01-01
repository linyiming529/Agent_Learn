# tool/ —— 工具与最小 Agent

和 `rag/`、`memory/` 一样，一个文件夹一个学习主题，三个文件 + 一份说明，不引入框架、不拆包。

写法照 **OpenAI function calling 官方文档**的标准三步：
1. 工具写成普通 Python 函数；
2. 一个 `TOOLS` 列表写清每个工具的名字、描述、参数（JSON Schema）；
3. 一个 `{名字: 函数}` 字典分发 `call(name, args)`；循环在 `minimal_agent.py`。

| 文件 | 干什么 |
|---|---|
| `tools.py` | 7 个工具 + `TOOLS` 声明 + `HANDLERS` + `call()`；直接运行是对话模式，`--manual` 手动调，`--selftest` 自检 |
| `minimal_agent.py` | 最小 tool-calling 循环：模型自己决定调谁；`--verbose` 打印每一步调了哪个工具 |
| `test_tool_select.py` | 工具自动选择测试：默认跑 7 个内置用例，`--interactive` 逐句输入 |

## 快速开始

```bash
python tool/tools.py               # 对话模式：直接说人话，模型自己挑工具（不显示工具清单）
python tool/tools.py --manual      # 开发者模式：显示工具清单，手动按 工具名+参数 调
python tool/tools.py --selftest    # 自动自检（含联网 web_search，可加 --offline 跳过）
python tool/minimal_agent.py       # 模型自动选工具跑内置示例；加 --verbose 看每步调了谁
python tool/test_tool_select.py    # 7 个用例测试自动选工具
```

## 已实现的 7 个工具

| 工具 | 做什么 | 关键参数 | 外部依赖 | 注意 |
|---|---|---|---|---|
| `get_time` | 当前日期/时间/星期 | 无 | 无 | 模型自己不知道“现在”，涉及时效必须调 |
| `calculator` | 算数学表达式 | `expression` | 无 | 走 `ast` 白名单求值，不用 `eval`，注入表达式会返回错误而非执行 |
| `read_file` | 读文本文件 | `path`, `max_chars` | 无 | 路径被锁在 `Agent_learning/` 内，`../` 越界会报错 |
| `write_file` | 写文本文件 | `path`, `content` | 无 | 会覆盖同名文件；生产环境应改成追加或加确认 |
| `http_fetch` | 抓网页正文纯文本 | `url`, `max_chars` | 网络 | 去掉 script/style/标签，截断返回 |
| `web_search` | 联网搜索，返回标题/链接/摘要 | `query`, `top_k` | 网络 + DeepSeek Key | 走 DeepSeek 官方 Search API（`POST /v1/tools/search`），复用 `.env` 里的 `LLM_API_KEY`，约 5 元/千次 |
| `run_python` | 子进程跑一段 Python | `code`, `timeout` | 无 | 等同给模型执行权，只适合本机学习场景 |

## 接进模型（4 行）

```python
from tools import TOOLS, call

payload = {"model": LLM_MODEL, "messages": messages, "tools": TOOLS}
...
result = call(name, json.loads(arguments))   # 永远返回字符串，失败也是可读的字符串
```

`call()` 把一切异常变成字符串而不是抛出来：模型看到“工具 X 执行失败：路径越界……”会自己改参数重试，这是 agent 自愈能力最便宜的做法。

## 重点：description 是写给模型看的

模型选不选这个工具、参数填得对不对，靠的全是 `TOOLS` 里的这几段话：

- `description`：说清**做什么 + 什么时候用**（“用于查实时信息、新闻、价格、版本号等知识截止之后的事”），别只写“搜索”。
- `properties` 每项带 `description` 和格式提示（“只写表达式，不要等号”“相对于 Agent_learning 的路径”）。
- `required` 只放真正必须的，可选参数给默认值。
- 参数名用 snake_case，越直白越好（`max_chars` 比 `ml` 好）。

## 更多常见工具（按类别）

| 类别 | 工具 | 作用 | 现实依赖 |
|---|---|---|---|
| 信息检索 | `web_search` | 实时信息、新闻、价格 | 搜索引擎 API / 免 key 抓取 |
| | `http_fetch` | 打开具体网址读正文 | 网络 |
| | `search_kb`（RAG 检索） | 从私有文档库找片段 | 已有 `minimal_rag` 的检索函数 |
| | `sql_query` | 查数据库（只读账号） | 数据库 |
| | `list_dir` / `glob` | 列目录、按模式找文件 | 文件系统 |
| 计算执行 | `calculator` | 精确算数、单位换算 | 无 |
| | `run_python` / 代码解释器 | 数据分析、图表 | 沙箱环境 |
| 记忆与状态 | `remember` / `recall` | 存/取长期记忆 | 已有 `minimal_memory` |
| | `todo_write` | 维护任务清单（计划、进度） | 无 |
| 沟通与行动 | `send_email` / `send_msg` | 发邮件、发消息 | SMTP / 企微 / 飞书 |
| | `create_event` | 建日历、提醒 | 日历 API |
| | `create_order` / `pay` | 下单、支付 | **必须人工确认 + 限额白名单** |
| 多模态 | `image_gen` | 生图 | 图像模型 API |
| | `ocr` / `transcribe` | 识别文字、转写语音 | 多模态 API |
| 浏览自动化 | `browser_navigate` / `click` / `screenshot` | 操作真实页面 | Playwright 等 |

选择原则：**能从本地资料/API 解决的别用浏览器；要动账、发信、删数据的工具必须加确认环节。**

## 再加一个工具（标准 3 步）

1. 写函数：`def translate(text: str, lang: str = "en") -> str: ...`
2. 在 `TOOLS` 里加一条声明：
   ```python
   {
       "type": "function",
       "function": {
           "name": "translate",
           "description": "把文本翻译成指定语言。用户要求翻译时使用。",
           "parameters": {
               "type": "object",
               "properties": {
                   "text": {"type": "string", "description": "要翻译的文本"},
                   "lang": {"type": "string", "description": "目标语言代码，默认 en"},
               },
               "required": ["text"],
           },
       },
   }
   ```
3. 在 `HANDLERS` 里加一行 `"translate": translate`；最后在 `_selftest` 加一行 `call("translate", {...})` 验证。

## 设计原则

1. **返回要短**：只回灌模型需要的东西（截断到几千字符），否则上下文很快被工具输出塞满。
2. **错误可读**：抛给人看的话，异常转成“哪里不对、怎么改”，模型才有机会自我修正。
3. **改状态要慎重**：读（搜索、读文件）随便用；写（`write_file`、发邮件、支付）要白名单目录或人工确认。
4. **工具别多**：先 3~7 个把循环跑通，description 互相重叠会让模型犹豫该选谁。
