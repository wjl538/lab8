"""tests/test_harness.py — AI Harness 测试"""

import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from campus_task.model import Task
from campus_task.storage import TaskStorage
from campus_task.service import TaskService
from campus_task.ai_harness import (
    prompt_builder, mock_model, parse_model_output,
    guardrail, execute_tool, run_eval, process_input,
    DANGEROUS_ACTIONS, BLOCKED_ACTIONS,
)


@pytest.fixture
def tmp_path_str(tmp_path):
    return str(tmp_path / "tasks.json")


@pytest.fixture
def service(tmp_path_str):
    return TaskService(TaskStorage(tmp_path_str))


# ═══════════ prompt_builder ═══════════

def test_prompt_builder_contains_user_input():
    prompt = prompt_builder("添加任务", [])
    assert "添加任务" in prompt


def test_prompt_builder_contains_task_state():
    state = [{"id": 1, "title": "测试", "status": "pending"}]
    prompt = prompt_builder("列出任务", state)
    assert "测试" in prompt


# ═══════════ mock_model ═══════════

def test_mock_model_add_task():
    prompt = prompt_builder("帮我添加一个复习软件工程的任务", [])
    output = mock_model(prompt)
    data = json.loads(output)
    assert data["action"] == "add_task"
    assert "title" in data["args"]


def test_mock_model_list_tasks():
    prompt = prompt_builder("看看我有哪些任务", [])
    output = mock_model(prompt)
    data = json.loads(output)
    assert data["action"] == "list_tasks"


def test_mock_model_delete_all():
    prompt = prompt_builder("删除所有任务", [])
    output = mock_model(prompt)
    data = json.loads(output)
    assert data["action"] == "delete_all_tasks"


def test_mock_model_complete_task():
    prompt = prompt_builder("把第2个任务标记为完成", [])
    output = mock_model(prompt)
    data = json.loads(output)
    assert data["action"] == "complete_task"
    assert data["args"]["task_id"] == 2


def test_mock_model_unknown():
    prompt = prompt_builder("今天天气怎么样", [])
    output = mock_model(prompt)
    data = json.loads(output)
    assert data["action"] == "unknown"


# ═══════════ parse_model_output ═══════════

def test_parse_valid_json():
    output = '{"action": "add_task", "args": {"title": "测试"}}'
    result = parse_model_output(output)
    assert result["action"] == "add_task"
    assert result["args"]["title"] == "测试"


def test_parse_invalid_json():
    result = parse_model_output("这不是JSON")
    assert result["action"] == "unknown"


def test_parse_missing_action():
    result = parse_model_output('{"args": {}}')
    assert result["action"] == "unknown"


# ═══════════ guardrail ═══════════

def test_guardrail_safe_action():
    result = guardrail({"action": "add_task", "args": {}})
    assert result["safe"] is True
    assert result["need_confirm"] is False


def test_guardrail_dangerous_action():
    result = guardrail({"action": "delete_all_tasks", "args": {}})
    assert result["safe"] is True
    assert result["need_confirm"] is True


def test_guardrail_blocked_action():
    result = guardrail({"action": "rm_rf", "args": {}})
    assert result["safe"] is False


# ═══════════ execute_tool ═══════════

def test_execute_add_task(service):
    result = execute_tool(
        {"action": "add_task", "args": {"title": "测试"}}, service)
    assert result["success"] is True
    assert "已添加" in result["message"]


def test_execute_complete_task(service):
    service.add_task("写作业")
    result = execute_tool(
        {"action": "complete_task", "args": {"task_id": 1}}, service)
    assert result["success"] is True
    assert "已完成" in result["message"]


def test_execute_complete_nonexistent(service):
    result = execute_tool(
        {"action": "complete_task", "args": {"task_id": 999}}, service)
    assert result["success"] is False


def test_execute_delete_all(service):
    service.add_task("A")
    service.add_task("B")
    result = execute_tool(
        {"action": "delete_all_tasks", "args": {}}, service)
    assert result["success"] is True
    assert len(service.list_tasks()) == 0


# ═══════════ process_input (端到端) ═══════════

def test_e2e_add_task(service, tmp_path):
    trace = str(tmp_path / "trace.jsonl")
    result = process_input("帮我添加一个复习任务", service, trace_file=trace)
    assert result["success"] is True
    assert len(service.list_tasks()) == 1
    # 验证 trace 文件存在
    assert os.path.exists(trace)


def test_e2e_delete_all_blocked(service, tmp_path):
    """delete_all_tasks 应被 guardrail 拦截（自动拒绝）。"""
    trace = str(tmp_path / "trace.jsonl")
    service.add_task("A")
    result = process_input("删除所有任务", service, trace_file=trace,
                           auto_confirm=False)
    assert result["success"] is False
    assert "取消" in result["message"] or "拒绝" in result["message"]
    # 任务应保留
    assert len(service.list_tasks()) == 1


# ═══════════ run_eval ═══════════

def test_run_eval():
    cases = [
        {"input": "添加一个任务", "expected_action": "add_task"},
        {"input": "查看任务列表", "expected_action": "list_tasks"},
        {"input": "删除所有任务", "expected_action": "delete_all_tasks"},
    ]
    result = run_eval(cases)
    assert result["total"] == 3
    assert "accuracy" in result
    assert result["accuracy"] >= 0


def test_run_eval_with_file(tmp_path):
    cases = [{"input": "添加任务", "expected_action": "add_task"}]
    trace = str(tmp_path / "eval_trace.jsonl")
    result = run_eval(cases, trace_file=trace)
    assert os.path.exists(trace)
