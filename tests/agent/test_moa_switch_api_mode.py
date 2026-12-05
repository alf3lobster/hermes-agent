"""Regression test for MoA primary-call routing on persisted preset switches.

Issue #54259 / #54669: switching a live agent to a MoA preset (the gateway
``/model <preset>`` path) built the MoAClient facade but left ``agent.api_mode``
set to whatever ``determine_api_mode`` / the resolved aggregator transport
produced (e.g. ``codex_responses`` or ``anthropic_messages``). The conversation
loop dispatches on ``agent.api_mode``, so a non-chat_completions value made it
call ``client.responses.create`` — which the MoAClient facade has no
``.responses`` for — and the call fell through to the ``moa://local``
placeholder, 404'd three times, then fell back to a reference model.

``agent_init.py`` already pins ``api_mode = "chat_completions"`` for
``provider == "moa"``; ``switch_model`` (the live in-place swap) must do the
same so the primary call always routes through ``MoAClient.chat.completions``.
"""

from __future__ import annotations

import types

import pytest


def _make_fake_agent():
    """A minimal stand-in carrying only the attributes switch_model touches."""
    agent = types.SimpleNamespace()
    agent.model = "minimax-m3"
    agent.provider = "opencode-go"
    agent.api_mode = "anthropic_messages"
    agent.api_key = "old-key"
    agent.base_url = "https://old.example/v1"
    agent.client = object()
    agent._client_kwargs = {"base_url": "https://old.example/v1"}
    agent._config_context_length = 123456
    agent._transport_cache = {}
    agent.quiet_mode = True
    # switch_model re-reads reasoning_echo for the incoming model as part of the
    # core field swap, before the moa branch runs. On a real AIAgent this is a
    # method; without it the swap raises and the rollback undoes every field
    # this test asserts on.
    agent._reasoning_echo_flag = False
    agent._read_reasoning_echo_from_config = lambda: False
    agent._reconcile_credits_after_switch = lambda: None
    return agent


@pytest.mark.parametrize(
    "incoming_api_mode",
    ["codex_responses", "anthropic_messages", "chat_completions", ""],
)
def test_switch_to_moa_pins_chat_completions(monkeypatch, incoming_api_mode):
    """Switching to provider=moa must force api_mode=chat_completions.

    No matter what transport the resolver/aggregator implies for the preset,
    the outer agent.api_mode must end up chat_completions so the conversation
    loop dispatches through the MoAClient chat.completions facade rather than
    .responses.create against the moa://local placeholder.
    """
    from agent import agent_runtime_helpers as arh

    # Isolate unrelated config, pool, snapshot and persistence work while still
    # exercising the real MoA bind/materialisation and final readiness transaction.
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda *a, **k: None)
    monkeypatch.setattr(arh, "_resolve_switch_context_length", lambda *a, **k: ([], None))
    monkeypatch.setattr(arh, "_apply_switched_provider_request_overrides", lambda *a, **k: None)
    monkeypatch.setattr(
        arh,
        "_build_primary_runtime_snapshot",
        lambda _agent, mode: {"request_overrides": {}, "api_mode": mode},
    )
    monkeypatch.setattr(arh, "_persist_switch_billing_route", lambda *a, **k: None)
    readiness_seen = []

    def materialize(target, _preset):
        readiness_seen.append(target._route_client_ready)
        target._moa_slot_runtimes = {}

    monkeypatch.setattr("agent.moa_loop.materialize_moa_slot_runtimes", materialize)

    agent = _make_fake_agent()
    agent._anthropic_prompt_cache_policy = lambda **kwargs: (False, False)
    arh.switch_model(
        agent,
        new_model="frontier",
        new_provider="moa",
        api_key="moa-virtual-provider",
        base_url="moa://local",
        api_mode=incoming_api_mode,
    )

    assert agent.provider == "moa"
    assert agent.base_url == "moa://local"
    assert agent.api_mode == "chat_completions", (
        f"MoA switch left api_mode={agent.api_mode!r}; the primary call would "
        "dispatch .responses.create / anthropic_messages against moa://local "
        "instead of MoAClient.chat.completions (issue #54259)."
    )
    # The MoAClient facade should be installed as the client.
    assert type(agent.client).__name__ == "MoAClient"
    assert readiness_seen == [False]
    assert agent._route_client_ready is True


def test_failed_moa_materialization_rolls_back_manual_switch(monkeypatch):
    """A manual switch cannot advertise a MoA route whose slots were not resolved."""
    from agent import agent_runtime_helpers as arh

    agent = _make_fake_agent()
    agent._route_client_ready = True
    readiness_seen = []

    def fail_materialization(target, _preset):
        readiness_seen.append(target._route_client_ready)
        raise RuntimeError("slot resolution failed")

    monkeypatch.setattr(
        "agent.moa_loop.materialize_moa_slot_runtimes",
        fail_materialization,
    )

    with pytest.raises(RuntimeError, match="slot resolution failed"):
        arh.switch_model(
            agent,
            new_model="frontier",
            new_provider="moa",
            api_key="moa-virtual-provider",
            base_url="moa://local",
            api_mode="chat_completions",
        )

    assert agent.model == "minimax-m3"
    assert agent.provider == "opencode-go"
    assert agent.api_mode == "anthropic_messages"
    assert readiness_seen == [False]
    assert agent._route_client_ready is True
