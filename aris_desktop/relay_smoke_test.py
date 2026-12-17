"""Crash-safe mailbox state for a Codex-agent-mediated ChatGPT relay smoke test."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

PHASES = ("PREPARED", "SEND_UNCERTAIN", "SENT_CONFIRMED", "RESPONSE_PENDING",
          "RESPONSE_RECEIVED", "COMPLETE", "FAILED", "INTERRUPTED_BUDGET")
ACK = re.compile(r"ARIS_RELAY_ACK\s+(\S+)\s+(\d+)")
PINNED_CHAT_PROJECTS = {
    "6b1a820d-1e98-83ed-8f3e-aba02ed2ba66": "g-p-6aa12943ae4c8191b1bfadf8f7d23bfb",
}


def markdown_text(value: str) -> str:
    value = re.sub(r"\\([_*`])", r"\1", value)
    return re.sub(r"`([^`\n]+)`", r"\1", value)


def exact_message_text(value: str) -> str:
    value = markdown_text(value)
    prefix = 'ARIS_TEXT_PAYLOAD_JSON\nDecode this JSON string as the exact ARIS message, then follow it:\n'
    if value.startswith(prefix):
        try:
            value = json.loads(value[len(prefix):])
        except json.JSONDecodeError:
            pass
    # App relay rendering can double-escape separators in this pinned source path.
    return re.sub(r'(G:)(\\+)(Hope)(\\+)(_YA_XYEV_SOSYN)',
                  lambda match: match.group(1)+'\\'+match.group(3)+'\\'+match.group(5), value)


def valid_thread_identity(thread: dict, state: dict, project_evidence: dict | None = None) -> bool:
    if thread.get("id") != state["thread_id"] or thread.get("kind") != "chatgpt":
        return False
    project_id = thread.get("projectId")
    if project_id is not None:
        return project_id == state["project_id"]
    # App history omits projectId on some reads. Accept only an explicit,
    # separately captured list_threads record for this exact thread/project.
    if isinstance(project_evidence, dict):
        record = project_evidence.get("thread_record", {})
        return (project_evidence.get("source") == "list_threads"
                and record.get("id") == state["thread_id"] == thread.get("id")
                and record.get("kind") == "chatgpt"
                and record.get("projectId") == state["project_id"])
    return PINNED_CHAT_PROJECTS.get(state["thread_id"]) == state["project_id"]


def valid_answer(reply: str, request_id: str, expected_thread: str, actual_thread: str,
                 expected: int = 5034) -> bool:
    match = ACK.search(markdown_text(reply))
    return actual_thread == expected_thread and bool(
        match and match.group(1) == request_id and int(match.group(2)) == expected)


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def prepare(path: Path, request_id: str, thread_id: str, project_id: str, *,
            message: str | None = None, expected: int = 5034, budget_seconds: int = 300,
            reserve_seconds: int = 30) -> dict:
    message = message or (f"ARIS_RELAY_PROBE {request_id}. Это транспортная проверка, а не новая "
                          f"исследовательская итерация. Вычисли 173*29+17. Верни одну строку: "
                          f"ARIS_RELAY_ACK {request_id} <численный результат>. Не выдавай новую задачу.")
    now = time.time()
    state = {"request_id": request_id, "thread_id": thread_id, "project_id": project_id,
             "message": message, "message_sha256": hashlib.sha256(message.encode()).hexdigest(),
             "expected": expected, "created_at": now, "deadline": now + budget_seconds,
             "reserve_seconds": reserve_seconds, "phase": "PREPARED", "send_calls": 0,
             "read_calls": 0, "history": [], "executed_operation_ids": [],
             "events": [{"phase": "PREPARED", "at": now}]}
    atomic_json(path, state)
    return state


def prepare_exchange(path: Path, request_id: str, thread_id: str, project_id: str,
                    message: str, marker: str, budget_seconds: int = 300,
                    reserve_seconds: int = 30, response_end_marker: str | None = None) -> dict:
    state = prepare(path, request_id, thread_id, project_id, message=message,
                    budget_seconds=budget_seconds, reserve_seconds=reserve_seconds)
    state["match_marker"] = marker
    if response_end_marker:
        state["response_end_marker"] = response_end_marker
    atomic_json(path, state)
    return state


def _read_state(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def renew_read_window(path: Path, budget_seconds: int = 300,
                      now: float | None = None) -> dict:
    """Start a bounded read-only recovery window after a consumed, uncertain SEND."""
    state = _read_state(path)
    now = time.time() if now is None else now
    pending = state.get("pending_command") or state.get("uncertain_send_command") or {}
    uncertain = (state.get("phase") == "SEND_UNCERTAIN" and pending.get("operation") == "SEND")
    resumed = (state.get("phase") == "RESPONSE_PENDING"
               and state.get("send_calls") == 1
               and (state.get("uncertain_send_command") or {}).get("operation") == "SEND")
    if (not (uncertain or resumed) or state.get("send_calls") != 1
            or pending.get("operation_id") not in state.get("executed_operation_ids", [])):
        raise RuntimeError("read recovery requires the exact consumed one-shot SEND")
    if state.get("pending_command", {}).get("operation") == "READ":
        raise RuntimeError("an existing READ must be resolved before opening another window")
    if state.get("recovery_windows", 0) >= 5:
        raise RuntimeError("read recovery limit reached")
    state.setdefault("expired_deadlines", []).append(state["deadline"])
    state["deadline"] = now + min(300, max(60, int(budget_seconds)))
    state["recovery_windows"] = state.get("recovery_windows", 0) + 1
    state.setdefault("events", []).append({"phase": state["phase"],
        "event": "read_only_recovery_window", "at": now,
        "deadline": state["deadline"], "window": state["recovery_windows"]})
    atomic_json(path, state)
    return state


def recover_expired_read_window(path: Path, receipt: dict, budget_seconds: int = 300,
                                now: float | None = None) -> dict:
    """Close an expired, consumed stale READ and open a bounded read-only window."""
    state = _read_state(path)
    now = time.time() if now is None else now
    command = state.get("pending_command") or {}
    if (state.get("phase") != "RESPONSE_PENDING" or state.get("send_calls") != 1
            or command.get("operation") != "READ"
            or command.get("operation_id") not in state.get("executed_operation_ids", [])
            or now < state["deadline"]):
        raise RuntimeError("recovery requires an expired, consumed READ")
    if (receipt.get("operation") != "READ"
            or receipt.get("operation_id") != command.get("operation_id")
            or receipt.get("request_id") != state["request_id"]
            or receipt.get("thread_id") != state["thread_id"]
            or receipt.get("project_id") != state["project_id"]):
        raise ValueError("expired READ receipt does not match pending command")
    snapshot = receipt.get("snapshot", {})
    outer = json.loads(snapshot["content"][0]["text"]) if snapshot.get("content") else snapshot
    if not valid_thread_identity(outer.get("thread", {}), state,
                                 receipt.get("thread_project_evidence")):
        raise ValueError("expired READ history is from the wrong conversation or Project")
    marker = state.get("match_marker", f"ARIS_RELAY_PROBE {state['request_id']}")
    matching = [turn for turn in outer.get("turns", []) if any(
        item.get("type") == "userMessage" and marker in markdown_text(
            item.get("text") or "".join(c.get("text", "") for c in item.get("content", [])))
        for item in turn.get("items", []))]
    if matching:
        raise RuntimeError("expired READ contains the request; preserve it for review, do not discard")
    if state.get("recovery_windows", 0) >= 5:
        raise RuntimeError("read recovery limit reached")
    old_deadline = state["deadline"]
    state["pending_command"] = None
    state["expired_deadlines"] = [*state.get("expired_deadlines", []), old_deadline]
    state["deadline"] = now + min(300, max(60, int(budget_seconds)))
    state["recovery_windows"] = state.get("recovery_windows", 0) + 1
    state["read_calls"] = state.get("read_calls", 0) + 1
    state.setdefault("events", []).append({"phase": state["phase"],
        "event": "expired_stale_read_recovered", "at": now,
        "operation_id": command["operation_id"], "old_deadline": old_deadline,
        "deadline": state["deadline"], "window": state["recovery_windows"]})
    atomic_json(path, state)
    return state


def issue_command(path: Path, operation: str, now: float | None = None) -> dict | None:
    state = _read_state(path)
    now = time.time() if now is None else now
    if state["phase"] in ("COMPLETE", "FAILED", "INTERRUPTED_BUDGET"):
        return None
    if state["deadline"] - now <= state.get("reserve_seconds", 30):
        record(path, "INTERRUPTED_BUDGET", interrupted_at=now,
               failure="insufficient time before next external operation")
        return None
    pending = state.get("pending_command")
    if pending:
        if pending["operation_id"] in state.get("executed_operation_ids", []):
            if not (operation == "READ" and pending.get("operation") == "SEND"
                    and state.get("phase") == "SEND_UNCERTAIN"
                    and state.get("send_calls") == 1):
                raise RuntimeError("Pending command was already consumed; retry is refused")
            state["uncertain_send_command"] = pending
            state["pending_command"] = None
        else:
            if pending["operation"] != operation:
                raise RuntimeError("Another command is still pending; duplicate/overlap refused")
            return pending
    if operation == "SEND":
        if state["phase"] != "PREPARED" or state.get("send_calls", 0):
            raise RuntimeError("SEND is allowed once, from PREPARED only")
        state["phase"] = "SEND_UNCERTAIN"
        state["send_calls"] = 1
    elif operation == "READ":
        uncertain_send = (state.get("phase") == "SEND_UNCERTAIN"
                          and state.get("send_calls") == 1
                          and (state.get("uncertain_send_command") or {}).get("operation_id")
                          in state.get("executed_operation_ids", []))
        if state.get("phase") not in ("SENT_CONFIRMED", "RESPONSE_PENDING") and not uncertain_send:
            raise RuntimeError("READ requires a confirmed or explicitly uncertain one-shot send")
        if state.get("reads_issued", 0) >= 5:
            raise RuntimeError("READ limit reached")
        previous = state.get("last_read_issued_at")
        if previous is not None and now - previous < 2:
            raise RuntimeError("READ interval must be at least two seconds")
        state["phase"] = "RESPONSE_PENDING"
        state["reads_issued"] = state.get("reads_issued", 0) + 1
        state["last_read_issued_at"] = now
    else:
        raise ValueError("operation must be SEND or READ")
    suffix = f"READ:{state['reads_issued']}" if operation == "READ" else operation
    operation_id = f"{state['request_id']}:{suffix}"
    command = {"operation_id": operation_id, "command_id": operation_id, "operation": operation,
               "request_id": state["request_id"], "thread_id": state["thread_id"],
               "project_id": state["project_id"], "deadline": state["deadline"],
               "issued_at": now, "issued_by": "python-controller", "python_authorized": True}
    if operation == "SEND":
        command.update(message=state["message"], message_sha256=state["message_sha256"])
    else:
        command.update(turnLimit=10, includeTurns=True)
    state["pending_command"] = command
    state.setdefault("events", []).append({"phase": state["phase"], "operation": operation,
                                             "command_id": command["command_id"], "at": now})
    atomic_json(path, state)
    atomic_json(path.with_name(command["command_id"].replace(":", "-") + ".json"), command)
    return command


def authorize_execution(path: Path, command_path: Path, operation_id: str,
                        thread_id: str, project_id: str, now: float | None = None) -> dict:
    """Consume one exact Python command before the mediator may call an App tool."""
    state = _read_state(path)
    now = time.time() if now is None else now
    command = json.loads(command_path.read_text(encoding="utf-8"))
    pending = state.get("pending_command") or {}
    expires_at = min(float(command.get("deadline", state["deadline"])) -
                     float(state.get("reserve_seconds", 30)),
                     float(command.get("issued_at", now)) + 270)
    if now >= expires_at:
        record(path, "INTERRUPTED_BUDGET", interrupted_at=now,
               failure="external operation cutoff reached before mediator execution",
               failed_operation_id=operation_id)
        raise TimeoutError("App operation not authorized after its operation cutoff")
    if state["phase"] in ("COMPLETE", "FAILED", "INTERRUPTED_BUDGET"):
        raise RuntimeError("terminal state does not authorize App operations")
    if not command.get("python_authorized") or command.get("issued_by") != "python-controller":
        raise PermissionError("command lacks Python authorization")
    if command != pending or operation_id != pending.get("operation_id"):
        raise PermissionError("operation_id is not the exact pending Python command")
    if (thread_id != state["thread_id"] or project_id != state["project_id"]
            or command.get("thread_id") != thread_id or command.get("project_id") != project_id
            or command.get("request_id") != state["request_id"]):
        raise PermissionError("command targets another request, conversation, or Project")
    if operation_id in state.get("executed_operation_ids", []):
        raise RuntimeError("operation_id was already consumed")
    state.setdefault("executed_operation_ids", []).append(operation_id)
    state["last_operation_started_at"] = now
    state.setdefault("events", []).append({"phase": state["phase"], "event": "operation_authorized",
                                            "operation_id": operation_id, "at": now})
    atomic_json(path, state)
    return {"authorized": True, "operation_id": operation_id, "started_at": now,
            "deadline": state["deadline"], "thread_id": thread_id, "project_id": project_id}


def restart_controller(path: Path, now: float | None = None) -> dict:
    state = _read_state(path)
    old_deadline = state["deadline"]
    state["restart_count"] = state.get("restart_count", 0) + 1
    state["restarted_at"] = time.time() if now is None else now
    state["deadline_preserved"] = state["deadline"] == old_deadline
    state.setdefault("events", []).append({"phase": state["phase"], "event": "restart",
                                            "at": state["restarted_at"], "deadline": old_deadline})
    atomic_json(path, state)
    return state


def repair_pending_id(path: Path) -> dict:
    state = _read_state(path)
    command = state.get("pending_command")
    if not command or command.get("operation") != "READ":
        raise RuntimeError("no pending READ command")
    command["command_id"] = f"{state['request_id']}:READ:{state['reads_issued']}"
    state["pending_command"] = command
    state.setdefault("events", []).append({"phase": state["phase"], "event": "read_command_id_repaired",
                                            "command_id": command["command_id"], "at": time.time()})
    atomic_json(path, state)
    atomic_json(path.with_name(command["command_id"].replace(":", "-") + ".json"), command)
    return command


def accept_send(path: Path, receipt: dict, now: float | None = None) -> dict:
    state = _read_state(path)
    now = time.time() if now is None else now
    if state["phase"] == "INTERRUPTED_BUDGET":
        return state
    if now >= state["deadline"]:
        return record(path, "INTERRUPTED_BUDGET", interrupted_at=now,
                      failure="deadline expired before accepting send receipt")
    command = state.get("pending_command") or {}
    if (command.get("operation") != "SEND" or receipt.get("operation") != "SEND"
            or receipt.get("operation_id") != command.get("operation_id")
            or command.get("operation_id") not in state.get("executed_operation_ids", [])
            or receipt.get("request_id") != state["request_id"]
            or receipt.get("thread_id") != state["thread_id"]
            or receipt.get("project_id") != state["project_id"]
            or receipt.get("tool_response", {}).get("threadId") != state["thread_id"]):
        raise ValueError("SEND receipt does not match pending command")
    return record(path, "SENT_CONFIRMED", pending_command=None,
                  send_receipt=receipt, send_confirmed_at=now)


def accept_read(path: Path, receipt: dict, now: float | None = None) -> dict:
    state = _read_state(path)
    now = time.time() if now is None else now
    if state["phase"] == "INTERRUPTED_BUDGET":
        return state
    if now >= state["deadline"]:
        return record(path, "INTERRUPTED_BUDGET", interrupted_at=now,
                      failure="deadline expired before accepting read receipt")
    command = state.get("pending_command") or {}
    if (command.get("operation") != "READ" or receipt.get("operation") != "READ"
            or receipt.get("operation_id") != command.get("operation_id")
            or command.get("operation_id") not in state.get("executed_operation_ids", [])
            or receipt.get("request_id") != state["request_id"]
            or receipt.get("thread_id") != state["thread_id"]
            or receipt.get("project_id") != state["project_id"]):
        raise ValueError("READ receipt does not match pending command")
    snapshot = receipt["snapshot"]
    outer = json.loads(snapshot["content"][0]["text"]) if snapshot.get("content") else snapshot
    thread = outer.get("thread", {})
    if not valid_thread_identity(thread, state, receipt.get("thread_project_evidence")):
        raise ValueError("READ history is from the wrong ChatGPT conversation or Project")
    messages = extract_messages(snapshot)
    matching = [i for i, (role, text) in enumerate(messages)
                if role == "user" and f"ARIS_RELAY_PROBE {state['request_id']}" in text]
    if len(matching) > 1:
        return record(path, "FAILED", failure="duplicate request in history", pending_command=None)
    if not matching:
        state["phase"] = "RESPONSE_PENDING"
        state["pending_command"] = None
        state["read_calls"] = state.get("read_calls", 0) + 1
        state.setdefault("events", []).append({"phase": state["phase"], "event": "no_matching_message",
                                                "at": now})
        atomic_json(path, state)
        return state
    index = matching[0]
    user_turn = next((t for t in snapshot.get("turns", []) if any(
        i.get("type") == "userMessage" and f"ARIS_RELAY_PROBE {state['request_id']}" in
        (i.get("text") or "".join(c.get("text", "") for c in i.get("content", [])))
        for i in t.get("items", []))), None)
    answer = next((text for role, text in messages[index + 1:] if role == "assistant"), "")
    if not user_turn or user_turn.get("status") != "completed" or not valid_answer(
            answer, state["request_id"], state["thread_id"], thread["id"], state["expected"]):
        state["phase"] = "RESPONSE_PENDING"
        state["pending_command"] = None
        state["read_calls"] = state.get("read_calls", 0) + 1
        state.setdefault("events", []).append({"phase": state["phase"], "event": "response_not_complete",
                                                "at": now})
        atomic_json(path, state)
        return state
    return record(path, "RESPONSE_RECEIVED", pending_command=None, read_calls=state.get("read_calls", 0) + 1,
                  response=answer, response_received_at=now, response_turn_id=user_turn.get("id"),
                  read_receipt=receipt)


def accept_history(path: Path, receipt: dict, now: float | None = None) -> dict:
    """Accept raw first-party thread history; the controller validates its protocol."""
    state = _read_state(path)
    now = time.time() if now is None else now
    command = state.get("pending_command") or {}
    if now >= state["deadline"]:
        return record(path, "INTERRUPTED_BUDGET", interrupted_at=now,
                      failure="deadline expired before accepting history")
    if (command.get("operation") != "READ" or receipt.get("operation") != "READ"
            or receipt.get("operation_id") != command.get("operation_id")
            or command.get("operation_id") not in state.get("executed_operation_ids", [])
            or receipt.get("request_id") != state["request_id"]
            or receipt.get("thread_id") != state["thread_id"]
            or receipt.get("project_id") != state["project_id"]):
        raise ValueError("READ receipt does not match pending Python command")
    snapshot = receipt["snapshot"]
    outer = json.loads(snapshot["content"][0]["text"]) if snapshot.get("content") else snapshot
    thread = outer.get("thread", {})
    if not valid_thread_identity(thread, state, receipt.get("thread_project_evidence")):
        raise ValueError("READ history is from the wrong conversation or Project")
    marker = state.get("match_marker", f"ARIS_RELAY_PROBE {state['request_id']}")
    matching = [turn for turn in outer.get("turns", []) if any(
        item.get("type") == "userMessage" and marker in markdown_text(
        item.get("text") or "".join(c.get("text", "") for c in item.get("content", [])))
        for item in turn.get("items", []))]
    if len(matching) > 1:
        return record(path, "FAILED", failure="duplicate request marker in history", pending_command=None)
    state["pending_command"] = None
    if not matching or matching[0].get("status") != "completed":
        state["phase"] = "RESPONSE_PENDING"
        state["read_calls"] = state.get("read_calls", 0) + 1
        atomic_json(path, state)
        return state
    turn = matching[0]
    user_text=next((item.get("text") or "".join(c.get("text", "") for c in item.get("content", []))
                    for item in turn.get("items", []) if item.get("type")=="userMessage" and marker in
                    markdown_text(item.get("text") or "".join(c.get("text", "") for c in item.get("content", [])))),"")
    exact_match = exact_message_text(user_text) == exact_message_text(state["message"])
    cap = command.get("maxOutputCharsPerItem")
    truncated_prefix_match = (not exact_match and isinstance(cap, int) and cap > 0
                              and len(user_text) == cap
                              and user_text == state["message"][:cap])
    if not exact_match and not truncated_prefix_match:
        raise ValueError("READ history does not contain the exact Python-issued message or a verified output-limit prefix")
    reply_items = [item for item in turn.get("items", []) if item.get("type") == "agentMessage"]
    replies = [item.get("text") or "".join(c.get("text", "") for c in item.get("content", []))
               for item in reply_items]
    if not replies:
        state["phase"] = "RESPONSE_PENDING"
        state["read_calls"] = state.get("read_calls", 0) + 1
        atomic_json(path, state)
        return state
    cap = command.get("maxOutputCharsPerItem")
    last_reply = reply_items[-1]
    read_truncated = (last_reply.get("truncated") is True
                  or (isinstance(cap, int) and cap > 0 and len(replies[-1]) >= cap))
    last_nonempty_line = next((line.strip() for line in reversed(markdown_text(replies[-1]).splitlines())
                               if line.strip()), "")
    missing_end_marker = bool(state.get("response_end_marker") and
        last_nonempty_line != state["response_end_marker"])
    incomplete = read_truncated or missing_end_marker
    if incomplete:
        return record(path, "RESPONSE_PENDING", pending_command=None,
            read_calls=state.get("read_calls", 0) + 1, response_incomplete=True,
            response_truncated=read_truncated,
            response_truncated_chars=len(replies[-1]), response_limit=cap,
            response_truncated_prefix=replies[-1], response_turn_id=turn.get("id"),
            response_user_message_id=next((item.get("id") for item in turn.get("items", [])
                if item.get("type") == "userMessage" and marker in markdown_text(
                    item.get("text") or "".join(c.get("text", "") for c in item.get("content", [])))), None),
            response_assistant_message_id=reply_items[-1].get("id"),
            response_incomplete_reason=('read_item_truncated' if read_truncated else 'missing_end_marker'))
    return record(path, "RESPONSE_RECEIVED", pending_command=None,
                  read_calls=state.get("read_calls", 0) + 1, response=replies[-1],
                  response_received_at=now, response_turn_id=turn.get("id"), read_receipt=receipt,
                  message_match_mode="truncated_prefix" if truncated_prefix_match else "exact",
                  observed_user_message_chars=len(user_text), expected_user_message_chars=len(state["message"]),
                  user_message_prefix_sha256=hashlib.sha256(user_text.encode("utf-8")).hexdigest())


def record(path: Path, phase: str, **fields) -> dict:
    state = json.loads(path.read_text(encoding="utf-8"))
    if phase not in PHASES:
        raise ValueError("unknown phase")
    if state["phase"] == "COMPLETE" and phase != "COMPLETE":
        raise ValueError("completed relay is immutable")
    state.update(fields, phase=phase)
    state.setdefault("events", []).append({"phase": phase, "at": time.time()})
    atomic_json(path, state)
    return state


def extract_messages(snapshot: dict) -> list[tuple[str, str]]:
    """Normalize read_thread ChatGPT items; caller passes unmodified tool result JSON."""
    outer = snapshot
    if "content" in outer and outer["content"]:
        outer = json.loads(outer["content"][0]["text"])
    result = []
    for turn in outer.get("turns", []):
        for item in turn.get("items", []):
            kind = item.get("type")
            text = item.get("text") or "".join(c.get("text", "") for c in item.get("content", []))
            if kind == "userMessage": result.append(("user", text))
            elif kind == "agentMessage": result.append(("assistant", text))
    return result


def observe(path: Path, snapshot: dict, read_count: int = 1, synthetic: bool = False) -> dict:
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["phase"] == "COMPLETE":
        return state
    if snapshot.get("thread", {}).get("id", state["thread_id"]) != state["thread_id"]:
        return record(path, "FAILED", failure="wrong conversation")
    if snapshot.get("thread", {}).get("kind", "chatgpt") != "chatgpt":
        return record(path, "FAILED", failure="not a ChatGPT conversation")
    if not valid_thread_identity(snapshot.get("thread", {}), state):
        return record(path, "FAILED", failure="wrong project")
    state["read_calls"] += read_count
    state["history"].append({"observed_at": time.time(), "synthetic": synthetic, "snapshot": snapshot})
    messages = extract_messages(snapshot)
    matching = [(i, role, text) for i, (role, text) in enumerate(messages)
                if role == "user" and f"ARIS_RELAY_PROBE {state['request_id']}" in text]
    if len(matching) > 1:
        state["phase"] = "FAILED"; state["failure"] = "duplicate user request"
    elif not matching:
        # A stale pre-send read is not proof of nondelivery; never retry automatically.
        state["phase"] = "SEND_UNCERTAIN" if state["phase"] in ("SEND_UNCERTAIN", "PREPARED") else state["phase"]
    else:
        index = matching[0][0]
        state["phase"] = "SENT_CONFIRMED"
        state["send_observed_at"] = state.get("send_observed_at", time.time())
        state["phase"] = "RESPONSE_PENDING"
        replies = [text for role, text in messages[index + 1:] if role == "assistant"]
        completed = any(t.get("status") == "completed" for t in snapshot.get("turns", []))
        if replies and completed:
            if valid_answer(replies[-1], state["request_id"], state["thread_id"],
                            snapshot["thread"]["id"]):
                state["phase"] = "RESPONSE_RECEIVED"
                state["response"] = replies[-1]
                state["response_received_at"] = time.time()
            elif "ARIS_RELAY_ACK" in markdown_text(replies[-1]):
                state["phase"] = "FAILED"; state["failure"] = "incomplete or mismatched ACK"
    state.setdefault("events", []).append({"phase": state["phase"], "at": time.time()})
    atomic_json(path, state)
    return state


def validate_negative_cases(request_id: str, thread_id: str) -> dict:
    return {"wrong_request_id_rejected": not valid_answer("ARIS_RELAY_ACK other 5034", request_id, thread_id, thread_id),
            "wrong_dialog_rejected": not valid_answer(f"ARIS_RELAY_ACK {request_id} 5034", request_id, thread_id, "other"),
            "incomplete_answer_rejected": not valid_answer(f"ARIS_RELAY_ACK {request_id}", request_id, thread_id, thread_id)}


def selfcheck() -> None:
    checks = validate_negative_cases("r", "chat")
    assert all(checks.values()), checks
    stale = {"thread": {"id": "chat", "kind": "chatgpt", "projectId": "project"}, "turns": []}
    assert not extract_messages(stale)
    assert ACK.search("ARIS_RELAY_ACK r 5034")
    assert valid_answer(r"ARIS\_RELAY\_ACK r 6034", "r", "chat", "chat", 6034)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.json"
        prepare(path, "r", "chat", "project")
        record(path, "SEND_UNCERTAIN", send_calls=1)
        assert observe(path, stale)["phase"] == "SEND_UNCERTAIN"
        wrong_chat = {"thread": {"id": "other", "projectId": "project", "kind": "chatgpt"}, "turns": []}
        assert observe(path, wrong_chat)["failure"] == "wrong conversation"
        prepare(path, "r", "chat", "project")
        record(path, "SEND_UNCERTAIN", send_calls=1)
        bad_project = {"thread": {"id": "chat", "projectId": "other", "kind": "chatgpt"}, "turns": []}
        assert observe(path, bad_project)["failure"] == "wrong project"
        prepare(path, "r", "chat", "project")
        record(path, "SEND_UNCERTAIN", send_calls=1)
        incomplete = {"thread": {"id": "chat", "projectId": "project", "kind": "chatgpt"},
                      "turns": [{"status": "completed", "items": [
                          {"type": "userMessage", "text": "ARIS_RELAY_PROBE r"},
                          {"type": "agentMessage", "text": "ARIS_RELAY_ACK r"}]}]}
        assert observe(path, incomplete)["phase"] == "FAILED"
        prepare(path, "r", "chat", "project")
        record(path, "COMPLETE", send_calls=1)
        before = path.read_bytes()
        assert observe(path, stale)["phase"] == "COMPLETE"
        assert path.read_bytes() == before
        stage2 = Path(directory) / "stage2.json"
        prepare(stage2, "r2", "chat", "project", expected=6034)
        command = issue_command(stage2, "SEND", now=time.time())
        deadline = _read_state(stage2)["deadline"]
        assert restart_controller(stage2)["deadline"] == deadline
        assert issue_command(stage2, "SEND")["command_id"] == command["command_id"]
        command_file = stage2.with_name(command["command_id"].replace(":", "-") + ".json")
        try:
            authorize_execution(stage2, command_file, command["operation_id"], "other", "project")
        except PermissionError:
            pass
        else:
            raise AssertionError("wrong conversation was authorized")
        tampered_file = Path(directory) / "unauthorized.json"
        tampered = dict(command, python_authorized=False)
        atomic_json(tampered_file, tampered)
        try:
            authorize_execution(stage2, tampered_file, command["operation_id"], "chat", "project")
        except PermissionError:
            pass
        else:
            raise AssertionError("command without Python authorization was authorized")
        assert authorize_execution(stage2, command_file, command["operation_id"], "chat", "project")["authorized"]
        try:
            authorize_execution(stage2, command_file, command["operation_id"], "chat", "project")
        except RuntimeError:
            pass
        else:
            raise AssertionError("duplicate operation_id was authorized")
        sent = {"operation": "SEND", "operation_id": command["operation_id"], "request_id": "r2", "thread_id": "chat", "project_id": "project",
                "tool_response": {"threadId": "chat"}}
        accept_send(stage2, sent)
        first_read = issue_command(stage2, "READ", now=time.time())
        read_file = stage2.with_name(first_read["command_id"].replace(":", "-") + ".json")
        authorize_execution(stage2, read_file, first_read["operation_id"], "chat", "project")
        accept_read(stage2, {"operation": "READ", "request_id": "r2", "thread_id": "chat",
            "operation_id": first_read["operation_id"], "project_id": "project", "snapshot": {"thread": {"id": "chat", "kind": "chatgpt",
            "projectId": "project"}, "turns": []}})
        second_read = issue_command(stage2, "READ", now=time.time() + 2.1)
        assert first_read["command_id"] != second_read["command_id"]
        late = Path(directory) / "late.json"
        prepare(late, "late", "chat", "project", expected=6034)
        late_state = _read_state(late)
        late_state["deadline"] = time.time() - 1
        atomic_json(late, late_state)
        assert issue_command(late, "SEND") is None
        interrupted = _read_state(late)
        late_snapshot = {"thread": {"id": "chat", "kind": "chatgpt", "projectId": "project"},
            "turns": [{"id": "turn", "status": "completed", "items": [
                {"type": "userMessage", "text": "ARIS_RELAY_PROBE late"},
                {"type": "agentMessage", "text": r"ARIS\_RELAY\_ACK late 6034"}]}]}
        receipt = {"operation": "READ", "request_id": "late", "thread_id": "chat",
                   "operation_id": "late:READ:1", "project_id": "project", "snapshot": late_snapshot}
        assert accept_read(late, receipt)["phase"] == "INTERRUPTED_BUDGET"
        assert _read_state(late) == interrupted
        cutoff = Path(directory) / "cutoff.json"
        prepare(cutoff, "cutoff", "chat", "project")
        cutoff_command = issue_command(cutoff, "SEND")
        cutoff_path = cutoff.with_name(cutoff_command["command_id"].replace(":", "-") + ".json")
        cutoff_start = _read_state(cutoff)["created_at"]
        try:
            authorize_execution(cutoff, cutoff_path, cutoff_command["operation_id"], "chat", "project",
                                now=cutoff_start + 270)
        except TimeoutError:
            pass
        else:
            raise AssertionError("external command was authorized at the 270-second cutoff")
        assert _read_state(cutoff)["phase"] == "INTERRUPTED_BUDGET"
        text_path = Path(directory) / "text.json"
        message = "[ARIS_REQ r-text]\nPython-issued test"
        prepare_exchange(text_path, "r-text", "chat", "project", message, "[ARIS_REQ r-text]")
        send = issue_command(text_path, "SEND")
        send_file = text_path.with_name(send["command_id"].replace(":", "-") + ".json")
        authorize_execution(text_path, send_file, send["operation_id"], "chat", "project")
        accept_send(text_path, {"operation":"SEND","operation_id":send["operation_id"],
            "request_id":"r-text","thread_id":"chat","project_id":"project",
            "tool_response":{"threadId":"chat"}})
        text_state = _read_state(text_path)
        text_state["last_read_issued_at"] = time.time() - 3
        atomic_json(text_path, text_state)
        read = issue_command(text_path, "READ")
        read_file = text_path.with_name(read["command_id"].replace(":", "-") + ".json")
        authorize_execution(text_path, read_file, read["operation_id"], "chat", "project")
        history = {"thread":{"id":"chat","kind":"chatgpt","projectId":"project"},
            "turns":[{"id":"turn","status":"completed","items":[
                {"type":"userMessage","text":message.replace("_",r"\_")},
                {"type":"agentMessage","text":"reply"}]}]}
        accepted = accept_history(text_path,{"operation":"READ","operation_id":read["operation_id"],
            "request_id":"r-text","thread_id":"chat","project_id":"project","snapshot":history})
        assert accepted["phase"] == "RESPONSE_RECEIVED" and accepted["response"] == "reply"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "arm", "observe", "complete", "selfcheck",
                                             "issue-send", "issue-send-wait", "issue-read", "restart",
                                             "accept-send", "accept-read", "repair-pending-id", "authorize"))
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--request-id", default="ARIS-RELAY-20261209-5A31")
    parser.add_argument("--thread-id", default="6b191e21-adcc-83ed-91ab-7ace66b9c830")
    parser.add_argument("--project-id", default="g-p-6aa12943ae4c8191b1bfadf8f7d23bfb")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--reads", type=int, default=1)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--budget-seconds", type=int, default=300)
    parser.add_argument("--expected", type=int, default=5034)
    parser.add_argument("--message")
    parser.add_argument("--message-file", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--operation-id")
    parser.add_argument("--command-file", type=Path)
    args = parser.parse_args()
    if args.command == "selfcheck": selfcheck(); print("selfcheck=passed")
    elif args.command == "prepare": print(json.dumps(prepare(args.path, args.request_id, args.thread_id,
        args.project_id, message=(args.message_file.read_text(encoding="utf-8") if args.message_file else args.message),
        expected=args.expected, budget_seconds=args.budget_seconds), ensure_ascii=False))
    elif args.command == "arm":
        state = json.loads(args.path.read_text(encoding="utf-8"))
        if state["phase"] != "PREPARED": raise SystemExit("not PREPARED")
        record(args.path, "SEND_UNCERTAIN", send_calls=1)
        print("SEND_UNCERTAIN checkpoint saved; terminate this process after the external send.", flush=True)
        while True: time.sleep(1)
    elif args.command == "complete":
        state = json.loads(args.path.read_text(encoding="utf-8"))
        if state["phase"] == "COMPLETE": print(json.dumps(state, ensure_ascii=False))
        elif state["phase"] != "RESPONSE_RECEIVED": raise SystemExit("no verified response to complete")
        else: print(json.dumps(record(args.path, "COMPLETE", completed_at=time.time()), ensure_ascii=False))
    elif args.command == "issue-send": print(json.dumps(issue_command(args.path, "SEND"), ensure_ascii=False))
    elif args.command == "issue-send-wait":
        print(json.dumps(issue_command(args.path, "SEND"), ensure_ascii=False), flush=True)
        while True: time.sleep(1)
    elif args.command == "issue-read": print(json.dumps(issue_command(args.path, "READ"), ensure_ascii=False))
    elif args.command == "restart": print(json.dumps(restart_controller(args.path), ensure_ascii=False))
    elif args.command == "repair-pending-id": print(json.dumps(repair_pending_id(args.path), ensure_ascii=False))
    elif args.command == "authorize": print(json.dumps(authorize_execution(args.path, args.command_file,
        args.operation_id, args.thread_id, args.project_id), ensure_ascii=False))
    elif args.command == "accept-send": print(json.dumps(accept_send(args.path, json.loads(args.receipt.read_text(encoding="utf-8"))), ensure_ascii=False))
    elif args.command == "accept-read": print(json.dumps(accept_read(args.path, json.loads(args.receipt.read_text(encoding="utf-8"))), ensure_ascii=False))
    else:
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
        print(json.dumps(observe(args.path, snapshot, read_count=args.reads,
                                 synthetic=args.synthetic), ensure_ascii=False))
