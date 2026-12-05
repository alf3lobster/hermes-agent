"""Compatibility surface for the tool schemas and call path.

Upstream moved the implementation to :mod:`tools.schemas` and :mod:`tools.calls`.  This shim also
retains Alfred's executor-issued command-authority receipts: calendar mutations receive exact,
one-use user-instruction provenance and Telegram continuations receive a bounded routing receipt.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional

from tools import calls as _calls
from tools.arg_coercion import coerce_tool_args
from tools.calls import (
    _AGENT_LOOP_TOOLS, _LEGACY_TOOL_ALIASES, _apply_transform_tool_result_hook, _approval_observability,
    _emit_post_tool_call_hook, handle_function_call, suppress_post_tool_call_hook,
)
from tools.context import CallIds as _CallIds, run_async as _run_async
from tools.registry import registry
from tools.results import _sanitize_tool_error
from tools.schemas import (
    TOOLSET_REQUIREMENTS, _DYNAMIC_SCHEMA_REWRITERS, _clear_tool_defs_cache, check_tool_availability,
    check_toolset_requirements, get_all_tool_names, get_available_toolsets, get_tool_definitions,
    get_toolset_for_tool,
)
from tools.toolsets import _LEGACY_TOOLSET_MAP, _apply_toolset_selection, _select_tool_names


_direct_user_task_context: ContextVar[Optional[str]] = ContextVar("direct_user_task_context", default=None)
_runtime_continuation_context: ContextVar[Any] = ContextVar("runtime_continuation_context", default=None)
_DIRECT_USER_DISPATCH_CAPABILITY = object()
_DIRECT_USER_DISPATCH_LOCK = threading.Lock()
_DIRECT_USER_DISPATCH_ISSUED: dict[str, _DirectUserDispatchProvenance] = {}
_DIRECT_USER_INSTRUCTION_USED: set[tuple[str, str, str, str, str]] = set()
_RUNTIME_CONTINUATION_CAPABILITY = object()
_RUNTIME_CONTINUATION_LOCK = threading.Lock()
_RUNTIME_CONTINUATION_ISSUED: dict[str, _RuntimeContinuationReceipt] = {}


@contextmanager
def _bind_executor_direct_user_task(
    user_task: str,
    capability: object,
    *,
    runtime_context: Optional[dict[str, str]] = None,
):
    """Bind transcript-owned user text only for the agent executor's private capability."""
    from agent.tool_executor import _DIRECT_USER_TASK_CAPABILITY

    if capability is not _DIRECT_USER_TASK_CAPABILITY:
        raise PermissionError("direct-user task binding requires the executor capability")
    token = _direct_user_task_context.set(user_task if isinstance(user_task, str) and user_task else None)
    continuation = _RuntimeContinuationContext.from_executor(runtime_context)
    continuation_token = _runtime_continuation_context.set(continuation)
    try:
        yield
    finally:
        _runtime_continuation_context.reset(continuation_token)
        _direct_user_task_context.reset(token)


@dataclass(frozen=True, slots=True)
class _RuntimeContinuationContext:
    capability: object
    session_id: str
    session_key: str
    source: str
    user_id: str
    chat_id: str
    chat_type: str
    thread_id: str
    platform_message_id: str

    @classmethod
    def from_executor(cls, raw: Optional[dict[str, str]]) -> Optional[_RuntimeContinuationContext]:
        fields = (
            "session_id", "session_key", "source", "user_id", "chat_id", "chat_type",
            "thread_id", "platform_message_id",
        )
        if not isinstance(raw, dict) or set(raw) != set(fields):
            return None
        if not all(isinstance(raw[field], str) for field in fields):
            return None
        return cls(_RUNTIME_CONTINUATION_CAPABILITY, *(raw[field] for field in fields))


@dataclass(frozen=True, slots=True)
class _RuntimeContinuationReceipt:
    capability: object
    nonce: str
    session_id: str
    session_key: str
    source: str
    user_id: str
    chat_id: str
    chat_type: str
    thread_id: str
    platform_message_id: str


def _issue_runtime_continuation_context(ids: _CallIds) -> Optional[_RuntimeContinuationReceipt]:
    from approval import context as approval_context

    context = _runtime_continuation_context.get()
    if (
        type(context) is not _RuntimeContinuationContext
        or context.capability is not _RUNTIME_CONTINUATION_CAPABILITY
        or not context.session_id
        or context.session_id != (ids.session_id or "")
        or not context.session_key
        or context.session_key != approval_context.get_current_session_key(default="")
        or context.source != "telegram"
        or context.chat_type != "dm"
        or not context.user_id
        or context.user_id != context.chat_id
        or not context.platform_message_id
    ):
        return None
    with _RUNTIME_CONTINUATION_LOCK:
        nonce = secrets.token_hex(16)
        while nonce in _RUNTIME_CONTINUATION_ISSUED:
            nonce = secrets.token_hex(16)
        receipt = _RuntimeContinuationReceipt(
            _RUNTIME_CONTINUATION_CAPABILITY,
            nonce,
            *(getattr(context, field) for field in (
                "session_id", "session_key", "source", "user_id", "chat_id", "chat_type",
                "thread_id", "platform_message_id",
            )),
        )
        _RUNTIME_CONTINUATION_ISSUED[nonce] = receipt
    return receipt


def _revoke_runtime_continuation_context(context: Any) -> None:
    if type(context) is not _RuntimeContinuationReceipt:
        return
    with _RUNTIME_CONTINUATION_LOCK:
        if _RUNTIME_CONTINUATION_ISSUED.get(context.nonce) is context:
            del _RUNTIME_CONTINUATION_ISSUED[context.nonce]


def consume_runtime_continuation_context(context: Any) -> dict[str, str]:
    """Atomically consume one executor-issued cross-dispatch routing receipt."""
    if type(context) is not _RuntimeContinuationReceipt or context.capability is not _RUNTIME_CONTINUATION_CAPABILITY:
        raise PermissionError("runtime continuation context is invalid")
    with _RUNTIME_CONTINUATION_LOCK:
        if _RUNTIME_CONTINUATION_ISSUED.get(context.nonce) is not context:
            raise PermissionError("runtime continuation context is invalid or already consumed")
        del _RUNTIME_CONTINUATION_ISSUED[context.nonce]
    return {
        field: getattr(context, field) for field in (
            "session_id", "session_key", "source", "user_id", "chat_id", "chat_type",
            "thread_id", "platform_message_id",
        )
    }


@dataclass(frozen=True, slots=True)
class _DirectUserDispatchProvenance:
    capability: object
    nonce: str
    tool_name: str
    user_task: str
    session_id: str
    turn_id: str
    tool_call_id: str
    session_key: str
    request_hash: str


def _issue_direct_user_dispatch_provenance(
    *,
    tool_name: str,
    user_task: str,
    session_id: str,
    turn_id: str,
    tool_call_id: str,
    request_args: dict[str, Any],
) -> _DirectUserDispatchProvenance:
    from approval import context as approval_context

    current = (
        approval_context._approval_session_id.get(),
        approval_context._approval_turn_id.get(),
        approval_context._approval_tool_call_id.get(),
    )
    supplied = (session_id, turn_id, tool_call_id)
    session_key = approval_context.get_current_session_key(default="")
    if (
        not all(isinstance(value, str) and value for value in (tool_name, user_task, session_key, *supplied))
        or current != supplied
        or _direct_user_task_context.get() != user_task
        or not isinstance(request_args, dict)
    ):
        raise PermissionError("direct-user dispatch provenance requires the genuine current tool runtime")
    request_hash = hashlib.sha256(
        json.dumps(request_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    provenance = _DirectUserDispatchProvenance(
        capability=_DIRECT_USER_DISPATCH_CAPABILITY,
        nonce=secrets.token_hex(16),
        tool_name=tool_name,
        user_task=user_task,
        session_id=session_id,
        turn_id=turn_id,
        tool_call_id=tool_call_id,
        session_key=session_key,
        request_hash=request_hash,
    )
    instruction_key = (
        session_key,
        session_id,
        turn_id,
        tool_name,
        hashlib.sha256(user_task.encode("utf-8")).hexdigest(),
    )
    with _DIRECT_USER_DISPATCH_LOCK:
        if instruction_key in _DIRECT_USER_INSTRUCTION_USED:
            raise PermissionError("direct-user instruction authority was already used")
        _DIRECT_USER_INSTRUCTION_USED.add(instruction_key)
        _DIRECT_USER_DISPATCH_ISSUED[provenance.nonce] = provenance
    return provenance


def consume_direct_user_dispatch_provenance(
    provenance: Any,
    *,
    expected_tool_name: str,
    expected_args: dict[str, Any],
) -> tuple[str, str, str, str]:
    from approval import context as approval_context

    if (
        type(provenance) is not _DirectUserDispatchProvenance
        or provenance.capability is not _DIRECT_USER_DISPATCH_CAPABILITY
        or provenance.tool_name != expected_tool_name
    ):
        raise PermissionError("direct-user dispatch provenance is invalid")
    current = (
        approval_context._approval_session_id.get(),
        approval_context._approval_turn_id.get(),
        approval_context._approval_tool_call_id.get(),
    )
    if current != (provenance.session_id, provenance.turn_id, provenance.tool_call_id):
        raise PermissionError("direct-user dispatch provenance does not match the current runtime")
    if approval_context.get_current_session_key(default="") != provenance.session_key:
        raise PermissionError("direct-user dispatch provenance does not match the current gateway session")
    expected_request_hash = hashlib.sha256(
        json.dumps(expected_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if expected_request_hash != provenance.request_hash:
        raise PermissionError("direct-user dispatch provenance does not match the exact request")
    with _DIRECT_USER_DISPATCH_LOCK:
        if _DIRECT_USER_DISPATCH_ISSUED.get(provenance.nonce) is not provenance:
            raise PermissionError("direct-user dispatch provenance is invalid or already consumed")
        del _DIRECT_USER_DISPATCH_ISSUED[provenance.nonce]
    return provenance.user_task, provenance.session_id, provenance.turn_id, provenance.tool_call_id


def _execute_tool_with_authority(
    function_name: str,
    function_args: dict[str, Any],
    original_args: dict[str, Any],
    ids: _CallIds,
    *,
    user_task: Optional[str],
    enabled_tools: Optional[list[str]],
    skip_tool_execution_middleware: bool,
) -> Any:
    """Upstream execution path plus exact, executor-minted authority for calendar writes."""
    dispatch_kwargs: dict[str, Any] = {
        "task_id": ids.task_id,
        "session_id": ids.session_id,
        "conversation_id": ids.conversation_id,
    }
    if function_name == "execute_code":
        dispatch_kwargs["turn_id"] = ids.turn_id
        dispatch_kwargs["enabled_tools"] = (
            enabled_tools if enabled_tools is not None else _calls.schemas._last_resolved_tool_names
        )
    else:
        dispatch_kwargs["user_task"] = user_task
    from agent.plugin_session_fork import current_turn_origin
    if (turn_origin := current_turn_origin()) is not None:
        dispatch_kwargs["turn_origin"] = turn_origin

    def _dispatch(next_args: dict[str, Any]) -> Any:
        from tools.connectors import dispatch_connector_call, is_connector_name
        if is_connector_name(function_name):
            return dispatch_connector_call(function_name, next_args, ids.tool_call_id, ids.turn_id, ids.task_id)
        return registry.dispatch(function_name, next_args, **dispatch_kwargs)

    with _calls._approval_observability(ids):
        dispatch_kwargs["dispatch_provenance"] = None
        dispatch_kwargs["continuation_context"] = None
        continuation_context = None
        if function_name == "piperis_calendar_write" and function_args.get("operation") in {"create", "update", "delete"}:
            try:
                dispatch_kwargs["dispatch_provenance"] = _issue_direct_user_dispatch_provenance(
                    tool_name=function_name,
                    user_task=user_task or "",
                    session_id=ids.session_id or "",
                    turn_id=ids.turn_id or "",
                    tool_call_id=ids.tool_call_id or "",
                    request_args=function_args,
                )
            except PermissionError:
                pass
            continuation_context = _issue_runtime_continuation_context(ids)
            dispatch_kwargs["continuation_context"] = continuation_context
        try:
            if skip_tool_execution_middleware:
                return _dispatch(function_args)
            from hermes_cli.middleware import run_tool_execution_middleware
            return run_tool_execution_middleware(
                function_name,
                function_args,
                _dispatch,
                original_args=original_args,
                **ids.hook_kwargs(),
            )
        finally:
            _revoke_runtime_continuation_context(continuation_context)


# ``tools.calls.handle_function_call`` resolves this module global at execution time. Installing the
# narrow wrapper here preserves the upstream refactor for every caller while retaining the local
# command-authority boundary used by the executor and calendar writer.
_calls._execute_tool = _execute_tool_with_authority
