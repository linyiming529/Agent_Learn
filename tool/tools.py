"""常用 Agent 工具集：每个工具 = 给模型看的 JSON Schema + 一个 Python 函数。

只用标准库。运行 `python tool/tools.py` 会打印工具清单并做离线自检；
加 `--net` 额外试联网的两只（web_search、http_fetch）。

接进模型时这样用：
    from tools import TOOLS, call
    payload = {"model": ..., "messages": messages, "tools": TOOLS}
    ...
    result = call(name, json.loads(arguments))   # 永远返回字符串，失败也是字符串

整体结构（从上往下读）：
    1. 路径与 .env 读取
    2. 功能实现：时间 / 计算器 / 读写文件 / 抓网页 / 联网搜索 / 跑代码
    3. 给模型看的工具声明 TOOLS + 名称到函数的映射 HANDLERS
    4. 统一入口 call()：查表 → 执行 → 异常转字符串
    5. 自检 _selftest()：直接跑各工具看输出
"""

from __future__ import annotations  # 允许在类型注解里写 list[str] / dict | None 这类新语法（3.9+ 兼容）

import argparse  # 解析命令行参数（--net）
import ast  # 把字符串解析成语法树，计算器靠它安全求值
import datetime as dt  # 取当前时间
import html  # 反转义网页里的 &amp; 等实体
import json  # 发 POST 请求体、解析响应
import math  # 计算器里的 sqrt/sin/cos/log
import operator  # 把 ast 的运算符节点映射成真实函数
import os  # 路径拼接、环境变量、删临时文件
import re  # 正则：去 HTML 标签、解析搜索结果
import subprocess  # run_python 用子进程执行代码
import sys  # sys.executable 拿到当前解释器路径
import urllib.error  # （预留给网络异常处理）
import urllib.parse  # 解析 URL、拼接查询参数、解码 uddg
import urllib.request  # 发 HTTP 请求（抓网页、搜索、Tavily）

HERE = os.path.dirname(os.path.abspath(__file__))  # 本文件所在目录：.../Agent_learning/tool
BASE_DIR = os.path.dirname(HERE)  # 上一级：.../Agent_learning；文件类工具只允许在这个目录里读写（安全边界）


def load_env(path: str) -> None:
    """读 .env（KEY=VALUE），已存在的环境变量不覆盖。"""
    if not os.path.exists(path):  # 文件不存在就什么都不做
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()  # 去掉首尾空白
            if line and not line.startswith("#") and "=" in line:  # 跳过空行、注释行、没有等号的行
                key, _, value = line.partition("=")  # 只按第一个等号切：KEY, '=', VALUE
                # setdefault：如果外部环境变量已经设置过就不覆盖，优先级：shell > 项目 .env
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# 先读 tool/.env（如有），再读共享的 Agent_learning/.env
load_env(os.path.join(HERE, ".env"))
load_env(os.path.join(BASE_DIR, ".env"))

# 抓网页时冒充普通浏览器，否则很多站点会拒绝默认的 python-urllib UA
UA = "Mozilla/5.0 (compatible; AgentLearning-tools/0.1)"


# ---------------- 时间 ----------------
def get_time() -> str:
    """返回本机当前时间（模型本身不知道“现在”）。"""
    # strftime 的占位符：%Y 四位年、%m 月、%d 日、%H 时、%M 分、%S 秒、%A 英文星期全名
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S %A")


# ---------------- 计算器 ----------------
# 计算器不用 eval()，而是把表达式解析成语法树后逐节点求值。
# 下面三张表就是“白名单”：只认识这些运算符和函数，其他语法一律拒绝。
_OPS = {  # 二元运算符：ast 节点类型 -> 真正做运算的函数
    ast.Add: operator.add,  # +
    ast.Sub: operator.sub,  # -
    ast.Mult: operator.mul,  # *
    ast.Div: operator.truediv,  # /
    ast.FloorDiv: operator.floordiv,  # //
    ast.Mod: operator.mod,  # %
    ast.Pow: operator.pow,  # **
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}  # 一元运算符：+x、-x
_FUNCS = {  # 允许调用的函数名 -> 对应 Python 函数
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "log": math.log,
}


def _eval_node(node: ast.AST) -> float:
    """递归求值一个语法树节点；遇到白名单之外的成分直接抛 ValueError。"""
    if isinstance(node, ast.Expression):  # 最外层壳：Expression(body=真正的表达式)
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        # 字面量数字，例如 3、2.5，直接返回它的值
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        # 二元运算 left op right：先递归算左右两边，再用对应函数算
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:  # 防止 9**9**9 这类把 CPU/内存打满
            raise ValueError("指数太大")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        # 一元运算，例如 -5、+3
        return _UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        # 函数调用 sqrt(2)：只认 _FUNCS 白名单里的名字，且参数逐个求值
        return _FUNCS[node.func.id](*[_eval_node(arg) for arg in node.args])
    # 其它一切（属性访问 __import__、下标、lambda、字符串……）都不允许
    raise ValueError(f"不支持的表达式成分：{type(node).__name__}")


def calculator(expression: str) -> str:
    """安全算数：走 ast 只认数字和四则/幂/少量数学函数，绝不用 eval()。"""
    tree = ast.parse(expression, mode="eval")  # mode="eval" 只允许一个表达式，不允许语句
    value = _eval_node(tree)  # 按白名单规则求值
    return f"{expression} = {value}"  # 连原表达式一起返回，模型和日志都好对照


# ---------------- 读写文件 ----------------
def _safe_path(path: str) -> str:
    """把 path 限制在 BASE_DIR 之内，防 ../ 越界读系统文件。"""
    # os.path.join(BASE_DIR, path)：相对路径拼到基准目录下；abspath 再把它规范成绝对路径（会把 ../ 消掉）
    full = os.path.abspath(os.path.join(BASE_DIR, path))
    # commonpath 求两者的公共前缀；等于 BASE_DIR 说明文件确实落在这个目录里面
    if os.path.commonpath([full, BASE_DIR]) != BASE_DIR:
        raise ValueError(f"路径越界：只能访问 {BASE_DIR} 目录内的文件")
    return full


def read_file(path: str, max_chars: int = 4000) -> str:
    full = _safe_path(path)  # 先过安全检查
    # utf-8 读，errors="replace" 遇到坏字节用代替符而不是抛异常
    # 多读 1 个字符：用来判断是不是超长，超了才加提示
    with open(full, encoding="utf-8", errors="replace") as fh:
        text = fh.read(max_chars + 1)
    if len(text) > max_chars:  # 说明内容比预算长
        return text[:max_chars] + f"\n…（已截断，只显示前 {max_chars} 个字符）"
    return text  # 没超长就整段返回


def write_file(path: str, content: str) -> str:
    full = _safe_path(path)
    parent = os.path.dirname(full)  # 目标文件所在目录
    if parent:  # 目录可能还没建（比如写 tool/notes/a.txt）
        os.makedirs(parent, exist_ok=True)  # exist_ok：目录已存在也不报错
    with open(full, "w", encoding="utf-8") as fh:  # "w" = 覆盖写，文件不存在会新建
        fh.write(content)
    # relpath 把绝对路径变成相对 Agent_learning 的短路径，回给模型看更清楚
    return f"已写入 {os.path.relpath(full, BASE_DIR)}（{len(content)} 字符）"


# ---------------- 抓网页 ----------------
def http_fetch(url: str, max_chars: int = 3000) -> str:
    """抓一个网页并把 HTML 剁成纯文本（去掉 script/style/标签，压缩空白）。"""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):  # 只允许网页协议，挡住 file:// 等
        raise ValueError("只支持 http/https 链接")
    req = urllib.request.Request(url, headers={"User-Agent": UA})  # 带上 UA
    with urllib.request.urlopen(req, timeout=20) as resp:  # 超时 20 秒
        raw = resp.read(500_000)  # 最多读 500KB，防止超大页面拖垮内存
        charset = resp.headers.get_content_charset() or "utf-8"  # 页面声明的编码，没有就当 utf-8
    text = raw.decode(charset, "replace")  # 字节串解码成字符串
    # (?is) 是“忽略大小写 + 让 . 匹配换行”；整段删掉 script/style/noscript 的内容
    text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)  # 再删掉剩下的所有 <...> 标签
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()  # 压缩空白，并把 &amp; 之类还原成字符
    if len(text) > max_chars:  # 太长就截断
        text = text[:max_chars] + "\n…（已截断）"
    return text


# ---------------- 联网搜索 ----------------
def _fmt_results(rows: list[tuple[str, str, str]]) -> str:
    """把三元组列表（标题, 链接, 摘要）统一排版成编号文本，喂给模型看。"""
    lines = []
    for i, (title, url, snippet) in enumerate(rows, 1):  # 从 1 开始编号
        lines.append(f"{i}. {title}\n   {url}\n   {snippet}")
    return "\n".join(lines) if lines else "（没有搜到结果）"


def _tavily_search(query: str, top_k: int, api_key: str) -> str:
    """Tavily 搜索 API（需要 key）：HTTP POST 一个 JSON，响应也是 JSON。"""
    body = json.dumps({"api_key": api_key, "query": query, "max_results": top_k}).encode("utf-8")  # 字符串转字节串
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=body,  # 带 body 就会发 POST
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    # 逐条取 title/url/content，摘要只留前 200 字符
    rows = [(r.get("title", ""), r.get("url", ""), (r.get("content") or "")[:200]) for r in data.get("results", [])]
    return _fmt_results(rows[:top_k])


def _strip_tags(fragment: str) -> str:
    """去掉一小段 HTML 里的标签并还原转义（结果标题里常带 <b> 高亮）。"""
    return html.unescape(re.sub(r"(?s)<[^>]+>", "", fragment)).strip()


def _ddg_search(query: str, top_k: int) -> str:
    """免 key 的 DuckDuckGo lite 版；被拦截时提示去配 TAVILY_API_KEY。"""
    url = "https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": query})  # 把 query 做 URL 编码
    headers = {  # 模拟浏览器，否则 lite 版会返回反爬页
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            page = resp.read().decode("utf-8", "replace")
    except Exception as exc:  # 网络不通/被墙/超时都归到这里
        raise RuntimeError(
            f"DuckDuckGo 访问失败（{exc}）；可在 Agent_learning/.env 配置 TAVILY_API_KEY 后改用 Tavily"
        ) from exc  # from exc 保留原始异常链，方便排查
    # 搜索结果每条是 <a ... class='result-link' ...>标题</a>；先整段捞出 <a> 再单独找 href
    anchors = re.findall(r'<a\b([^>]*class=[\'"]result-link[\'"][^>]*)>(.*?)</a>', page, re.S)
    # 摘要各自在 <td class='result-snippet'>...</td> 里，和 anchors 按顺序一一对应
    snippets = re.findall(r'<td[^>]*class=[\'"]result-snippet[\'"][^>]*>(.*?)</td>', page, re.S)
    rows = []
    for i, (attrs, title) in enumerate(anchors[:top_k]):
        href = re.search(r'href=[\'"]([^\'"]+)', attrs)  # 从属性串里抠出 href
        if not href:
            continue
        href = html.unescape(href.group(1))
        # DDG 的结果链接是跳转链 //duckduckgo.com/l/?uddg=<真实地址的URL编码>
        # parse_qs 解开查询串，取出 uddg；没有 uddg 说明是直链，补上 https: 即可
        uddg = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg")
        target = uddg[0] if uddg else ("https:" + href if href.startswith("//") else href)
        snippet = _strip_tags(snippets[i]) if i < len(snippets) else ""  # 没有摘要就留空
        rows.append((_strip_tags(title), target, snippet[:200]))
    if not rows:  # 页面拿到了但解析不出结果，通常是反爬验证页
        raise RuntimeError("DuckDuckGo 返回页面里没有解析到结果（可能被反爬拦截）")
    return _fmt_results(rows)


def web_search(query: str, top_k: int = 5) -> str:
    """搜索引擎：配了 TAVILY_API_KEY 走 Tavily，否则退回 DuckDuckGo。"""
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if key:  # 有 key 用正式 API，结果更稳
        return _tavily_search(query, top_k, key)
    return _ddg_search(query, top_k)  # 没 key 走免 key 的网页版


# ---------------- 跑代码 ----------------
def run_python(code: str, timeout: int = 10) -> str:
    """独立子进程跑一段 Python 并回传 stdout/stderr。只适合本机可信场景。"""
    proc = subprocess.run(
        # [解释器, -I, -c, 代码]：-I 隔离模式，不读 PYTHON* 环境变量、不加当前目录到 sys.path
        [sys.executable, "-I", "-c", code],
        capture_output=True,  # 捕获 stdout 和 stderr，不直接打到终端
        text=True,  # 以字符串（而非字节）返回
        encoding="utf-8",
        errors="replace",
        timeout=timeout,  # 超时会抛 TimeoutExpired，由 call() 兜成字符串
    )
    out = (proc.stdout or "").strip()  # 正常输出
    err = (proc.stderr or "").strip()  # 报错输出
    merged = out if not err else (out + "\n[stderr]\n" + err).strip()  # 拼在一起
    merged = merged[:2000] or "（无输出）"  # 截断到 2000 字符；空就写占位
    return f"exit={proc.returncode}\n{merged}"  # 带上退出码，模型能判断成功还是失败


# ---------------- 给模型看的工具声明（OpenAI / DeepSeek 兼容格式） ----------------
def _tool(name: str, description: str, properties: dict, required: list[str]):
    """把名字/描述/参数拼成 OpenAI tools 参数要求的 JSON Schema 结构。

    返回的大致长这样：
        {"type": "function",
         "function": {"name": ..., "description": ..., "parameters": {"type": "object",
                      "properties": {...}, "required": [...]}}}
    模型不读你的代码，只读这段描述来决定要不要调、参数怎么填。
    """
    return {
        "type": "function",
        "function": {
            "name": name,  # 必须和 HANDLERS 里的键一致，模型返回的就是这个名字
            "description": description,  # 写在 description 里的“什么时候用”最关键
            "parameters": {  # 参数用 JSON Schema 描述：object 类型 + 每个字段的类型/说明 + 必填列表
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# 每个工具一条声明，和下面的 HANDLERS 一一对应
TOOLS = [
    _tool(
        "get_time",
        "获取当前日期、时间和星期。用户问“今天几号”“现在几点”或需要计算日期差时使用。",
        {},  # 没有参数
        [],  # 也没有必填项
    ),
    _tool(
        "calculator",
        "计算数学表达式，支持 + - * / // % **、括号、sqrt/sin/cos/log/abs/round。不要心算，算数一律调它。",
        {"expression": {"type": "string", "description": "如 '(25 * 4 + 7) / 3'，只写表达式，不要等号"}},
        ["expression"],
    ),
    _tool(
        "read_file",
        "读取工作目录内的文本文件，返回前 max_chars 个字符。用户提到某个文件或需要引用资料原文时使用。",
        {
            "path": {"type": "string", "description": "相对于 Agent_learning 目录的路径，如 rag/sample.txt"},
            "max_chars": {"type": "integer", "description": "最多返回多少字符，默认 4000"},
        },
        ["path"],  # max_chars 可选，不必填
    ),
    _tool(
        "write_file",
        "把文本写入工作目录内的文件（覆盖），用于保存笔记、报告、结果。",
        {
            "path": {"type": "string", "description": "相对于 Agent_learning 目录的路径"},
            "content": {"type": "string", "description": "要写入的完整文本"},
        },
        ["path", "content"],
    ),
    _tool(
        "http_fetch",
        "抓取一个网页的正文纯文本（已去掉标签），用于查看某个网址里到底写了什么。",
        {
            "url": {"type": "string", "description": "http/https 开头的完整网址"},
            "max_chars": {"type": "integer", "description": "最多返回多少字符，默认 3000"},
        },
        ["url"],
    ),
    _tool(
        "web_search",
        "联网搜索。用于查实时信息、新闻、价格、最新版本等知识截止之后的事；返回标题、链接、摘要。",
        {
            "query": {"type": "string", "description": "搜索关键词，尽量具体"},
            "top_k": {"type": "integer", "description": "返回条数，默认 5"},
        },
        ["query"],
    ),
    _tool(
        "run_python",
        "在独立子进程里执行一段 Python 代码并返回输出。用于数据处理、精确计算、验证想法。",
        {
            "code": {"type": "string", "description": "完整可运行的 Python 代码"},
            "timeout": {"type": "integer", "description": "超时秒数，默认 10"},
        },
        ["code"],
    ),
]

# 名字 -> 函数 的查找表；call() 靠它把模型给的名字变成真正的函数调用
HANDLERS = {
    "get_time": get_time,
    "calculator": calculator,
    "read_file": read_file,
    "write_file": write_file,
    "http_fetch": http_fetch,
    "web_search": web_search,
    "run_python": run_python,
}


def call(name: str, arguments: dict | None = None) -> str:
    """执行一个工具。任何异常都变成可读字符串返回，好让模型自己看到错误后重试。"""
    handler = HANDLERS.get(name)  # 用模型给的名字查表
    if handler is None:  # 模型编了一个不存在的工具名：不崩，告诉它有哪些可用的
        return f"工具调用失败：未知工具 {name!r}，可用工具：{', '.join(HANDLERS)}"
    try:
        # **(arguments or {})：把字典展开成关键字参数，例如 {"expression": "1+1"} -> calculator(expression="1+1")
        # str() 保证返回值一律是字符串（工具返回数字也能直接塞进 message content）
        return str(handler(**(arguments or {})))
    except Exception as exc:  # noqa: BLE001 —— 故意兜底：参数不对/超时/路径越界都变成文字
        return f"工具 {name} 执行失败：{type(exc).__name__}: {exc}"


def _selftest(with_net: bool) -> None:
    """自检：先打印工具清单，再挨个调一遍看输出对不对。"""
    print("=== 工具清单 ===")
    for item in TOOLS:  # 遍历工具声明，打印名字和描述
        fn = item["function"]
        print(f"- {fn['name']}: {fn['description']}")

    print("\n=== 离线自检 ===")
    print("[get_time]", call("get_time"))  # 无参数工具：arguments 传 None 也行
    print("[calculator]", call("calculator", {"expression": "(1 + 2) * 3 ** 2 / 4"}))
    # 故意传一段恶意表达式，应被 ast 白名单拒绝，而不是真的执行
    print("[calculator 坏输入]", call("calculator", {"expression": "__import__('os').system('dir')"}))
    # .replace("\n", " ⏎ ") 只是为了让打印结果占一行，不影响工具本身
    print("[read_file]", call("read_file", {"path": "rag/sample.txt", "max_chars": 80}).replace("\n", " ⏎ "))
    print("[read_file 越界]", call("read_file", {"path": "../RAG-Anything/README.md"}))  # 应被路径检查拦住
    print("[write_file]", call("write_file", {"path": "tool/_selftest_tmp.txt", "content": "hello tool"}))
    print("[run_python]", call("run_python", {"code": "print(6 * 7)"}).replace("\n", " | "))
    print("[未知工具]", call("nope"))  # 应返回“未知工具”提示而不是抛异常

    if with_net:  # 联网测试单独开关，默认不跑（慢、依赖外网）
        print("\n=== 联网自检 ===")
        print("[web_search]")
        print(call("web_search", {"query": "DeepSeek latest model", "top_k": 3}))
        print("[http_fetch]")
        print(call("http_fetch", {"url": "https://example.com", "max_chars": 120}).replace("\n", " "))

    # 清理自检时 write_file 产生的临时文件
    tmp = os.path.join(HERE, "_selftest_tmp.txt")
    if os.path.exists(tmp):
        os.remove(tmp)


if __name__ == "__main__":  # 只有“直接运行本文件”时才执行，被 import 时不执行
    ap = argparse.ArgumentParser(description="常用 Agent 工具集（自检）")
    ap.add_argument("--net", action="store_true", help="额外测试 web_search 和 http_fetch")  # 出现 --net 则 True
    _selftest(ap.parse_args().net)
