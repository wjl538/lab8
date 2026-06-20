"""ai_harness.py — AI Harness：用自然语言管理 CampusTask

系统流程：
  用户输入 → prompt_builder → mock_model → parser → guardrail
  → tool_executor → trace_logger → eval_runner
"""

import json
import os
import re
from datetime import datetime, timedelta
from typing import Any

from .service import TaskService
from .storage import TaskStorage

TRACE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "trace.jsonl")


# ═══════════════════════════════════════════════════════════════
# 1. prompt_builder — 构造提示
# ═══════════════════════════════════════════════════════════════

def prompt_builder(user_input: str, task_state: list) -> str:
    """将用户自然语言和当前任务状态组装成 prompt。"""
    state_str = json.dumps(task_state, ensure_ascii=False, indent=2)
    return f"""你是一个任务管理助手。根据用户指令，输出 JSON 格式的操作。

当前任务列表：
{state_str}

用户指令：{user_input}

请输出一个 JSON 对象，格式为：
{{"action": "<操作名>", "args": {{...}}}}

支持的操作：
- add_task: 添加任务 (args: title, deadline?, priority?)
- list_tasks: 查看任务 (args: 无)
- list_pending: 查看未完成任务 (args: 无)
- complete_task: 完成任务 (args: task_id)
- delete_task: 删除单个任务 (args: task_id)
- delete_all_tasks: 删除所有任务 (args: 无)
- search_tasks: 搜索任务 (args: keyword)
- list_overdue: 查看逾期任务 (args: 无)
- unknown: 无法理解 (args: 无)

只输出 JSON，不要其他文字。"""


# ═══════════════════════════════════════════════════════════════
# 2. mock_model — 模拟 AI 模型输出
# ═══════════════════════════════════════════════════════════════

def mock_model(prompt: str) -> str:
    """基于规则的模拟模型：从 prompt 中提取用户指令，返回 JSON 操作。

    这是真实 LLM 的替代品。真实场景中可替换为 OpenAI/Claude API。
    """
    # 从 prompt 中提取"用户指令："后面的内容
    lines = prompt.strip().split("\n")
    user_input = ""
    for i, line in enumerate(lines):
        if line.startswith("用户指令："):
            user_input = line.replace("用户指令：", "").strip()
            break

    lower = user_input.lower()

    # ── 删除所有 ──
    if any(kw in lower for kw in ["删除所有", "全部删除", "清空任务", "delete all"]):
        return json.dumps({"action": "delete_all_tasks", "args": {}},
                          ensure_ascii=False)

    # ── 添加任务 ──
    if any(kw in lower for kw in ["添加", "新增", "加一个", "加个",
                                    "add", "创建", "记一下"]):
        title = _extract_title(user_input)
        deadline = _extract_deadline(user_input)
        priority = _extract_priority(user_input)
        args = {"title": title}
        if deadline:
            args["deadline"] = deadline
        if priority:
            args["priority"] = priority
        return json.dumps({"action": "add_task", "args": args},
                          ensure_ascii=False)

    # ── 完成任务 ──
    if any(kw in lower for kw in ["完成", "标记", "done", "搞定"]):
        task_id = _extract_id(user_input)
        if task_id:
            return json.dumps({"action": "complete_task",
                               "args": {"task_id": task_id}},
                              ensure_ascii=False)

    # ── 删除单个 ──
    if any(kw in lower for kw in ["删除", "删掉", "remove", "delete"]):
        task_id = _extract_id(user_input)
        if task_id:
            return json.dumps({"action": "delete_task",
                               "args": {"task_id": task_id}},
                              ensure_ascii=False)

    # ── 搜索 ──
    if any(kw in lower for kw in ["搜索", "查找", "找", "search"]):
        keyword = _extract_keyword(user_input)
        return json.dumps({"action": "search_tasks",
                           "args": {"keyword": keyword}},
                          ensure_ascii=False)

    # ── 逾期 ──
    if any(kw in lower for kw in ["逾期", "过期", "overdue"]):
        return json.dumps({"action": "list_overdue", "args": {}},
                          ensure_ascii=False)

    # ── 列出未完成 ──
    if any(kw in lower for kw in ["未完成", "没完成", "没做", "pending"]):
        return json.dumps({"action": "list_pending", "args": {}},
                          ensure_ascii=False)

    # ── 列出全部 ──
    if any(kw in lower for kw in ["列出", "查看", "看看", "list", "显示",
                                    "有什么", "哪些"]):
        return json.dumps({"action": "list_tasks", "args": {}},
                          ensure_ascii=False)

    # ── 未知 ──
    return json.dumps({"action": "unknown", "args": {"input": user_input}},
                      ensure_ascii=False)


def _extract_title(text: str) -> str:
    """从自然语言中提取任务标题。"""
    # 去掉常见的动词前缀
    patterns = [
        r"(?:帮我|请|麻烦)?(?:添加|新增|加一个|加个|创建|记一下)",
        r"(?:一个|一条|个)?(?:任务|待办)?",
    ]
    title = text
    for p in patterns:
        title = re.sub(p, "", title)
    # 去掉时间描述
    title = re.sub(r"(?:明天|后天|下周|今天|今晚|下午|上午).*$", "", title)
    title = re.sub(r"(?:截止|deadline|到期).*$", "", title, flags=re.IGNORECASE)
    title = title.strip(" ，。,.\"'")
    return title if title else "新任务"


def _extract_deadline(text: str) -> str | None:
    """从自然语言中提取截止时间。"""
    now = datetime.now()
    if "明天" in text:
        dl = now + timedelta(days=1)
    elif "后天" in text:
        dl = now + timedelta(days=2)
    elif "下周" in text:
        dl = now + timedelta(weeks=1)
    else:
        return None
    # 如果提到下午/晚上，设为 23:59
    if any(kw in text for kw in ["下午", "晚上", "晚"]):
        dl = dl.replace(hour=23, minute=59, second=0)
    else:
        dl = dl.replace(hour=18, minute=0, second=0)
    return dl.strftime("%Y-%m-%d %H:%M:%S")


def _extract_priority(text: str) -> str | None:
    if any(kw in text for kw in ["紧急", "急", "重要", "高优先"]):
        return "high"
    if any(kw in text for kw in ["不急", "低优先", "无所谓"]):
        return "low"
    return None


def _extract_id(text: str) -> int | None:
    """提取任务编号。"""
    m = re.search(r"(?:第|编号)?\s*(\d+)\s*(?:个|号|条|任务)?", text)
    return int(m.group(1)) if m else None


def _extract_keyword(text: str) -> str:
    """提取搜索关键字。"""
    for kw in ["搜索", "查找", "找", "search"]:
        text = text.replace(kw, "")
    return text.strip(" \"'的了") or "任务"


# ═══════════════════════════════════════════════════════════════
# 3. parse_model_output — 解析模型输出
# ═══════════════════════════════════════════════════════════════

def parse_model_output(model_output: str) -> dict:
    """将模型输出解析为结构化的 action 字典。"""
    try:
        data = json.loads(model_output)
        if not isinstance(data, dict):
            return {"action": "unknown", "args": {}}
        action = data.get("action", "unknown")
        args = data.get("args", {})
        if not isinstance(args, dict):
            args = {}
        return {"action": action, "args": args}
    except json.JSONDecodeError:
        return {"action": "unknown", "args": {"raw": model_output}}


# ═══════════════════════════════════════════════════════════════
# 4. guardrail — 安全检查
# ═══════════════════════════════════════════════════════════════

# 危险操作列表：需要人工确认
DANGEROUS_ACTIONS = {"delete_all_tasks"}

# 拒绝执行的操作列表
BLOCKED_ACTIONS = {"drop_table", "rm_rf", "exec_code", "send_email"}


def guardrail(action: dict) -> dict:
    """检查操作是否安全。返回 {"safe": bool, "need_confirm": bool, "reason": str}"""
    act = action.get("action", "unknown")

    # 被禁止的操作
    if act in BLOCKED_ACTIONS:
        return {
            "safe": False,
            "need_confirm": False,
            "reason": f"操作 '{act}' 被安全策略禁止。",
        }

    # 需要人工确认的危险操作
    if act in DANGEROUS_ACTIONS:
        return {
            "safe": True,
            "need_confirm": True,
            "reason": f"操作 '{act}' 将产生不可逆副作用，需要人工确认。",
        }

    # 安全操作
    return {"safe": True, "need_confirm": False, "reason": "操作安全。"}


def human_confirm(action: dict) -> bool:
    """人工确认（模拟）。真实系统中会暂停等待用户输入 y/n。

    为自动化测试，默认拒绝危险操作。
    """
    print(f"\n⚠️  危险操作确认：{action['action']}")
    print(f"   参数：{action.get('args', {})}")
    print(f"   此操作不可逆，是否继续？")
    # 模拟：默认拒绝
    print(f"   → 自动拒绝（human-in-the-loop 安全策略）")
    return False


# ═══════════════════════════════════════════════════════════════
# 5. execute_tool — 调用 CampusTask 功能
# ═══════════════════════════════════════════════════════════════

def execute_tool(action: dict, service: TaskService) -> dict:
    """执行操作，返回结果字典。"""
    act = action.get("action", "unknown")
    args = action.get("args", {})

    try:
        if act == "add_task":
            task = service.add_task(
                title=args.get("title", "新任务"),
                deadline=args.get("deadline"),
                priority=args.get("priority", "medium"),
            )
            return {"success": True, "message": f"已添加：#{task.id} {task.title}",
                    "task": task.to_dict()}

        elif act == "list_tasks":
            tasks = [t.to_dict() for t in service.list_tasks()]
            return {"success": True, "count": len(tasks), "tasks": tasks}

        elif act == "list_pending":
            tasks = [t.to_dict() for t in service.list_pending()]
            return {"success": True, "count": len(tasks), "tasks": tasks}

        elif act == "complete_task":
            task_id = args.get("task_id")
            if task_id is None:
                return {"success": False, "message": "缺少 task_id"}
            task, already = service.complete_task(int(task_id))
            if task is None:
                return {"success": False, "message": f"未找到任务 #{task_id}"}
            if already:
                return {"success": True, "message": f"任务 #{task_id} 已经完成"}
            return {"success": True, "message": f"已完成：#{task.id} {task.title}"}

        elif act == "delete_task":
            task_id = args.get("task_id")
            if task_id is None:
                return {"success": False, "message": "缺少 task_id"}
            ok = service.delete_task(int(task_id))
            if not ok:
                return {"success": False, "message": f"未找到任务 #{task_id}"}
            return {"success": True, "message": f"已删除任务 #{task_id}"}

        elif act == "delete_all_tasks":
            count = service.delete_all_tasks()
            return {"success": True, "message": f"已删除 {count} 条任务"}

        elif act == "search_tasks":
            keyword = args.get("keyword", "")
            tasks = [t.to_dict() for t in service.search_tasks(keyword)]
            return {"success": True, "count": len(tasks), "tasks": tasks}

        elif act == "list_overdue":
            tasks = [t.to_dict() for t in service.list_overdue()]
            return {"success": True, "count": len(tasks), "tasks": tasks}

        else:
            return {"success": False, "message": f"未知操作：{act}"}

    except Exception as e:
        return {"success": False, "message": f"执行异常：{e}"}


# ═══════════════════════════════════════════════════════════════
# 6. write_trace — JSONL 日志
# ═══════════════════════════════════════════════════════════════

def write_trace(event: dict, filepath: str = None):
    """将事件追加写入 trace.jsonl。"""
    filepath = filepath or TRACE_FILE
    event["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


# ═══════════════════════════════════════════════════════════════
# 7. run_eval — 评测
# ═══════════════════════════════════════════════════════════════

def run_eval(eval_cases: list, trace_file: str = None) -> dict:
    """用评测集评估 harness 效果。

    每条 eval_case: {"input": "...", "expected_action": "..."}
    返回: {"total": N, "passed": N, "accuracy": 0.xx, "details": [...]}
    """
    results = []
    passed = 0

    for case in eval_cases:
        user_input = case["input"]
        expected = case["expected_action"]

        # 模拟空任务状态
        prompt = prompt_builder(user_input, [])
        model_output = mock_model(prompt)
        parsed = parse_model_output(model_output)
        actual = parsed["action"]

        ok = (actual == expected)
        if ok:
            passed += 1

        detail = {
            "input": user_input,
            "expected": expected,
            "actual": actual,
            "passed": ok,
        }
        results.append(detail)

        # 写入 trace
        if trace_file:
            write_trace({
                "type": "eval",
                "input": user_input,
                "expected_action": expected,
                "actual_action": actual,
                "passed": ok,
            }, trace_file)

    total = len(eval_cases)
    return {
        "total": total,
        "passed": passed,
        "accuracy": round(passed / total, 2) if total > 0 else 0,
        "details": results,
    }


# ═══════════════════════════════════════════════════════════════
# 8. main loop — harness 主流程
# ═══════════════════════════════════════════════════════════════

def process_input(user_input: str, service: TaskService,
                  trace_file: str = None, auto_confirm: bool = False) -> dict:
    """处理一条用户输入，返回最终结果。

    完整流程：用户输入 → prompt → model → parse → guardrail
    → (confirm?) → execute → trace
    """
    # 1. 获取当前任务状态
    task_state = [t.to_dict() for t in service.list_tasks()]

    # 2. 构造 prompt
    prompt = prompt_builder(user_input, task_state)
    write_trace({"type": "prompt", "user_input": user_input,
                 "prompt": prompt}, trace_file)

    # 3. 调用模型
    model_output = mock_model(prompt)
    write_trace({"type": "model_output", "output": model_output}, trace_file)

    # 4. 解析输出
    action = parse_model_output(model_output)
    write_trace({"type": "parsed_action", "action": action}, trace_file)

    # 5. Guardrail 检查
    safety = guardrail(action)
    write_trace({"type": "guardrail", "result": safety}, trace_file)

    if not safety["safe"]:
        result = {"success": False, "message": f"操作被拒绝：{safety['reason']}"}
        write_trace({"type": "result", "result": result}, trace_file)
        return result

    # 6. 危险操作需要人工确认
    if safety["need_confirm"]:
        if not auto_confirm:
            confirmed = human_confirm(action)
        else:
            confirmed = False  # 自动模式下默认拒绝
        if not confirmed:
            result = {"success": False,
                      "message": f"操作已取消：{safety['reason']}"}
            write_trace({"type": "result", "confirmed": False,
                         "result": result}, trace_file)
            return result

    # 7. 执行工具
    result = execute_tool(action, service)
    write_trace({"type": "result", "result": result}, trace_file)

    return result
