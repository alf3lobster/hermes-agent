"""Tests for per-turn primary runtime restoration and transport recovery.

Verifies that:
1. Fallback is turn-scoped: a new turn restores the primary model/provider
2. The fallback chain index resets so all fallbacks are available again
3. Context compressor state is restored alongside the runtime
4. Transient transport errors get one recovery cycle before fallback
5. Recovery is skipped for aggregator providers (OpenRouter, Nous)
6. Non-transport errors don't trigger recovery
"""

import time
from hermes_time import deadline_clock
from unittest.mock import MagicMock, patch

import pytest

from agent.route_binding import RouteCommittedError
from run_agent import AIAgent


def _make_tool_defs(*names: str) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]


def _make_agent(
    fallback_model=None,
    provider="custom",
    base_url="https://my-llm.example.com/v1",
    request_overrides=None,
):
    """Create a minimal AIAgent with optional fallback config."""
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        # Unit tests must not probe live endpoints. The compressor resolves
        # context length lazily via a real network call against base_url; for
        # reachable hosts (the nous portal case) the endpoint's answer for the
        # empty test model (32K) trips agent_init's 64K floor and fails the
        # test on network behavior, not code under test.
        patch(
            "agent.context_compressor.get_model_context_length",
            return_value=200_000,
        ),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        agent = AIAgent(
            api_key="test-key-12345678",
            base_url=base_url,
            provider=provider,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=fallback_model,
            request_overrides=dict(request_overrides or {}),
        )
        agent.client = MagicMock()
        return agent


def _mock_resolve(base_url="https://openrouter.ai/api/v1", api_key="fallback-key-1234"):
    """Helper to create a mock client for resolve_provider_client."""
    mock_client = MagicMock()
    mock_client.api_key = api_key
    mock_client.base_url = base_url
    return mock_client


# =============================================================================
# _primary_runtime snapshot
# =============================================================================



# =============================================================================
# _restore_primary_runtime()
# =============================================================================

class TestRestorePrimaryRuntime:
    def test_noop_when_not_fallback(self):
        agent = _make_agent()
        assert agent._fallback_activated is False
        assert agent._restore_primary_runtime() is False

    def test_reasoning_replay_verdict_does_not_follow_the_session_to_another_route(self):
        """#61552: a replay kill switch tripped on one route must not disable replay on the next."""
        agent = _make_agent(fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
        tripped = (False, True)

        def verdict():
            return agent._codex_reasoning_replay_enabled, agent._codex_reasoning_replay_rejected

        agent._codex_reasoning_replay_enabled, agent._codex_reasoning_replay_rejected = tripped
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(_mock_resolve(), None)):
            assert agent._try_activate_fallback() is True
        assert verdict() == (True, False)

        # The fallback never tripped; restoring the primary brings back the verdict it earned.
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True
        assert verdict() == tripped

    def test_rejection_verdicts_stay_with_the_route_that_earned_them(self):
        """A reasoning or stream_options rejection learned on one route must not shape the fallback
        route's requests, and the primary gets its own verdicts back (not the fallback's) on restore."""
        from agent.route_verdicts import ROUTE_REJECTION_FIELDS

        agent = _make_agent(fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
        primary = dict(zip(ROUTE_REJECTION_FIELDS, (True, False, True, False)))
        for name, value in primary.items():
            setattr(agent, name, value)

        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(_mock_resolve(), None)):
            assert agent._try_activate_fallback() is True
        assert {name: getattr(agent, name) for name in ROUTE_REJECTION_FIELDS} == dict.fromkeys(ROUTE_REJECTION_FIELDS, False)

        for name in ROUTE_REJECTION_FIELDS:
            setattr(agent, name, not primary[name])
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True
        assert {name: getattr(agent, name) for name in ROUTE_REJECTION_FIELDS} == primary



    def test_does_not_label_temporary_model_restore_as_fallback_recovery(self):
        """`/model --once` reuses restore with no provider fallback lifecycle."""
        agent = _make_agent()
        agent.model = "temporary-model"
        agent.provider = "openrouter"
        agent._fallback_activated = True
        emitted = []
        agent._emit_status = emitted.append

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True

        # The runtime change re-probes compression feasibility (a diagnostic, not a restore label).
        assert [m for m in emitted if "restored" in str(m).lower() or "fallback" in str(m).lower()] == []

    def test_restore_retry_preserves_fallback_identity_after_partial_failure(self):
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        agent.model = "primary-model"
        agent._primary_runtime["model"] = "primary-model"
        mock_client = _mock_resolve()
        with patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(mock_client, None),
        ):
            assert agent._try_activate_fallback() is True

        emitted = []
        agent._emit_status = emitted.append
        with (
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch.object(
                agent.context_compressor,
                "update_model",
                side_effect=[RuntimeError("transient restore failure"), None],
            ),
        ):
            assert agent._restore_primary_runtime() is False
            assert agent._restore_primary_runtime() is True

        # Exactly one restore notice, emitted only by the successful retry.
        assert len(emitted) == 1
        assert "primary-model" in emitted[0]
        assert "anthropic/claude-sonnet-4" in emitted[0]

    def test_post_commit_restore_failure_reports_committed_inert_primary(self):
        """Published primary state is success-with-inert-client, not a retryable restore rejection."""
        from agent.route_binding import RouteCommittedError

        agent = _make_agent()
        agent.model = "fallback-model"
        agent.provider = "custom"
        agent._fallback_activated = True
        agent._provider_fallback_active = True
        agent._provider_fallback_route = ("fallback-model", "custom")
        agent._provider_fallback_tool_policy = "none"

        def commit_then_fail(target, *_args, **_kwargs):
            target.model = "primary-model"
            target.provider = "openrouter"
            target._fallback_activated = False
            target._provider_fallback_active = False
            target._provider_fallback_route = None
            target._provider_fallback_tool_policy = "inherit"
            target._route_client_ready = False
            raise RouteCommittedError("committed route maintenance failed")

        with patch("agent.route_binding.reinstall_primary_runtime", side_effect=commit_then_fail):
            with pytest.raises(RouteCommittedError, match="committed route maintenance failed"):
                agent._restore_primary_runtime()

        assert agent.model == "primary-model"
        assert agent._provider_fallback_tool_policy == "inherit"
        assert agent._route_client_ready is False
        assert agent._fallback_activated is False

    def test_resets_fallback_index(self):
        """After restore, the full fallback chain should be available again."""
        agent = _make_agent(
            fallback_model=[
                {"provider": "openrouter", "model": "model-a"},
                {"provider": "anthropic", "model": "model-b"},
            ],
        )
        # Advance through the chain
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback()

        assert agent._fallback_index == 1  # consumed one entry

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            agent._restore_primary_runtime()

        assert agent._fallback_index == 0  # reset for next turn

    def test_restores_compressor_state(self):
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        original_ctx_len = agent.context_compressor.context_length
        original_threshold = agent.context_compressor.threshold_tokens

        # Simulate fallback modifying compressor
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback()

        # Manually simulate compressor being changed (as _try_activate_fallback does)
        agent.context_compressor.context_length = 32000
        agent.context_compressor.threshold_tokens = 25600

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            agent._restore_primary_runtime()

        assert agent.context_compressor.context_length == original_ctx_len
        assert agent.context_compressor.threshold_tokens == original_threshold

    def test_restores_prompt_caching_flag(self):
        agent = _make_agent()
        original_caching = agent._use_prompt_caching

        # Simulate fallback changing the caching flag
        agent._fallback_activated = True
        agent._use_prompt_caching = not original_caching

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            agent._restore_primary_runtime()

        assert agent._use_prompt_caching == original_caching

    def test_restores_request_overrides(self):
        original_overrides = {"extra_body": {"reasoning": {"effort": "medium"}}}
        agent = _make_agent(request_overrides=original_overrides)
        agent._fallback_activated = True
        agent.request_overrides = {"extra_body": {"fallback_only": True}}

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent.request_overrides == original_overrides
        assert agent.request_overrides is not agent._primary_runtime["request_overrides"]

    def test_restore_skips_cross_provider_pool_entry(self):
        """Restore must not swap in a fallback provider credential for the primary runtime."""

        class _Entry:
            provider = "openrouter"
            id = "fallback-entry"
            label = "fallback"
            runtime_api_key = "fallback-key"
            runtime_base_url = "https://openrouter.ai/api/v1"
            access_token = "fallback-key"

        class _Pool:
            provider = "openrouter"

            def has_available(self, **_kwargs):
                return True

            def select(self, **_kwargs):
                return _Entry()

        agent = _make_agent(
            provider="custom",
            base_url="https://primary.example.com/v1",
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        original_base_url = agent.base_url
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback()
        agent._credential_pool = _Pool()
        agent._swap_credential = MagicMock()

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent.provider == "custom"
        assert agent.base_url == original_base_url
        agent._swap_credential.assert_not_called()

    def test_restore_keeps_primary_base_url_when_fallback_pool_attached(self):
        """Issue #56885: plain-provider primary must not inherit a fallback
        provider's base_url via the restore-path pool reselect.

        Repro: primary is openai-api/gpt-5.5, a transient failure falls back to
        deepseek and attaches deepseek's credential pool. On the next turn the
        restore reselect must NOT swap in the deepseek entry — otherwise the
        request goes out as model=gpt-5.5 to base_url=api.deepseek.com → 404.
        """

        class _DeepseekEntry:
            provider = "deepseek"
            id = "dsk-1"
            label = "deepseek-key"
            runtime_api_key = "sk-deepseek-xxx"
            runtime_base_url = "https://api.deepseek.com/v1"
            base_url = "https://api.deepseek.com/v1"
            access_token = "sk-deepseek-xxx"

        class _DeepseekPool:
            provider = "deepseek"

            def has_available(self, **_kwargs):
                return True

            def select(self, **_kwargs):
                return _DeepseekEntry()

        agent = _make_agent(
            provider="openai-api",
            base_url="https://api.openai.com/v1",
            fallback_model={"provider": "deepseek", "model": "deepseek-v4-flash"},
        )
        primary_base_url = agent.base_url
        primary_provider = agent.provider
        mock_client = _mock_resolve(base_url="https://api.deepseek.com/v1")
        with patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(mock_client, None),
        ):
            agent._try_activate_fallback()
        # Fallback attached deepseek's pool; simulate it surviving into the next turn.
        agent._credential_pool = _DeepseekPool()
        agent._swap_credential = MagicMock()

        primary_pool = MagicMock()
        primary_pool.provider = primary_provider
        primary_pool.has_available.return_value = False
        with (
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch("agent.credential_pool.load_pool", return_value=primary_pool) as load_pool,
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent.provider == primary_provider
        assert agent.base_url == primary_base_url
        assert "deepseek" not in str(agent.base_url)
        assert agent._credential_pool is None
        load_pool.assert_not_called()
        agent._swap_credential.assert_not_called()

    def test_restore_preserves_snapshot_with_no_pool_without_reloading(self):
        """A fallback pool must never remain attached to the restored primary."""
        agent = _make_agent(
            provider="openai-api",
            base_url="https://api.openai.com/v1",
        )
        agent._fallback_activated = True
        fallback_pool = MagicMock()
        fallback_pool.provider = "deepseek"
        agent._credential_pool = fallback_pool

        with (
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch(
                "agent.credential_pool.load_pool",
                side_effect=RuntimeError("auth store unavailable"),
            ),
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent.provider == "openai-api"
        assert agent._credential_pool is None

    def test_rejected_primary_publication_never_loads_pool_during_preparation(self):
        """The real restore call graph reaches publication before reopening auth state."""
        agent = _make_agent(
            provider="openai-api",
            base_url="https://api.openai.com/v1",
            fallback_model={
                "provider": "deepseek",
                "model": "deepseek-v4-flash",
                "tool_policy": "none",
            },
        )
        fallback_client = _mock_resolve(base_url="https://api.deepseek.com/v1")
        with patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(fallback_client, "deepseek-v4-flash"),
        ):
            assert agent._try_activate_fallback() is True

        agent._compression_feasibility_checked = True
        retained_pool = MagicMock()
        retained_pool.provider = "openai-api"
        retained_pool.next_available_at.side_effect = AssertionError("primary preparation inspected cooldowns")
        retained_pool.lift_reopened_cooldowns.side_effect = AssertionError("primary preparation probed quota")
        agent._primary_credential_pool = retained_pool
        load_pool = MagicMock(side_effect=AssertionError("pool opened before primary publication"))
        build_client = MagicMock(return_value=MagicMock())
        revalidate = MagicMock(side_effect=AssertionError("compression probe before primary publication"))
        with (
            patch("agent.process_bootstrap.OpenAI", build_client),
            patch("agent.credential_pool.load_pool", load_pool),
            patch("agent.conversation_compression_feasibility.revalidate_compression_feasibility", revalidate),
            patch(
                "agent.route_binding._commit_route_agent",
                side_effect=RuntimeError("injected primary publication rejection"),
            ),
        ):
            assert agent._restore_primary_runtime() is False

        load_pool.assert_not_called()
        retained_pool.next_available_at.assert_not_called()
        retained_pool.lift_reopened_cooldowns.assert_not_called()
        build_client.assert_not_called()
        revalidate.assert_not_called()
        assert agent.provider == "deepseek"
        assert agent._provider_fallback_tool_policy == "none"

    def test_postcommit_primary_client_failure_keeps_committed_route_inert(self):
        agent = _make_agent(
            provider="openai-api",
            base_url="https://api.openai.com/v1",
            fallback_model={
                "provider": "deepseek",
                "model": "deepseek-v4-flash",
                "tool_policy": "none",
            },
        )
        fallback_client = _mock_resolve(base_url="https://api.deepseek.com/v1")
        with patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(fallback_client, "deepseek-v4-flash"),
        ):
            assert agent._try_activate_fallback() is True

        observed = []

        def fail_after_commit(target, *_args, **_kwargs):
            observed.append((target.provider, target._provider_fallback_active))
            raise RuntimeError("injected postcommit client failure")

        with patch("agent.agent_runtime_helpers._rebuild_primary_client", side_effect=fail_after_commit):
            with pytest.raises(RouteCommittedError, match="postcommit client failure"):
                agent._restore_primary_runtime()

        assert observed == [("openai-api", False)]
        assert agent.provider == "openai-api"
        assert agent._provider_fallback_active is False
        assert agent._provider_fallback_tool_policy == "inherit"
        assert agent._route_client_ready is False

    def test_restore_does_not_attach_pool_absent_from_snapshot(self):
        """A pool attached after the snapshot must not change the committed route."""

        class _Entry:
            provider = "custom:myllm"
            id = "custom-entry"
            label = "myllm"
            runtime_api_key = "custom-key"
            runtime_base_url = "https://my-llm.example.com/v1"
            access_token = "custom-key"

        class _Pool:
            provider = "custom:myllm"

            def has_available(self, **_kwargs):
                return True

            def select(self, **_kwargs):
                return _Entry()

        agent = _make_agent(provider="custom", base_url="https://my-llm.example.com/v1")
        agent._fallback_activated = True
        agent._credential_pool = _Pool()
        agent._swap_credential = MagicMock()

        with (
            patch(
                "agent.credential_pool.get_custom_provider_pool_key",
                return_value="custom:myllm",
            ),
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent._credential_pool is None
        agent._swap_credential.assert_not_called()

    def test_restore_reloads_named_custom_pool_by_scoped_key(self):
        class _Entry:
            provider = "custom:gemini-display"
            id = "gemini-key"
            label = "gemini"
            runtime_api_key = "gemini-key"
            access_token = "gemini-key"

        primary_pool = MagicMock()
        primary_pool.provider = "custom:gemini-display"
        primary_pool.has_available.return_value = True
        primary_pool.select.return_value = _Entry()

        fallback_pool = MagicMock()
        fallback_pool.provider = "openrouter"
        config = {
            "custom_providers": [
                {
                    "name": "Legacy Provider",
                    "base_url": "https://legacy.example/v1",
                }
            ],
            "providers": {
                "gemini-no-filter": {
                    "name": "Gemini Display",
                    "api": "https://generativelanguage.googleapis.com/v1beta",
                }
            },
        }
        # The session was built on this config: its snapshot records the entry as the owner.
        with patch("agent.credential_pool._load_config_safe", return_value=config):
            agent = _make_agent(
                provider="custom:gemini-no-filter",
                base_url="https://generativelanguage.googleapis.com/v1beta",
            )
        agent._fallback_activated = True
        agent._credential_pool = fallback_pool
        agent._swap_credential = MagicMock()

        with (
            patch("agent.credential_pool._load_config_safe", return_value=config),
            patch("agent.credential_pool.load_pool", return_value=primary_pool) as load_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent._credential_pool is None
        load_pool.assert_not_called()
        agent._swap_credential.assert_not_called()

    def test_restore_reselects_within_exact_snapshotted_pool_before_readiness(self):
        from agent.primary_runtime_snapshot import _snapshot_primary_runtime

        class _Entry:
            provider = "custom"
            id = "current-entry"
            label = "current"
            runtime_api_key = "current-key"
            access_token = "current-key"
            runtime_base_url = "https://my-llm.example.com/v1"

        agent = _make_agent()
        primary_pool = MagicMock()
        primary_pool.provider = agent.provider
        primary_pool.model = agent.model
        primary_pool.select.return_value = _Entry()
        agent._credential_pool = primary_pool
        agent._credential_pool_entry_id = "frozen-entry"
        _snapshot_primary_runtime(agent)

        def swap(entry):
            agent.api_key = entry.runtime_api_key
            agent._credential_pool_entry_id = entry.id
            return True

        agent._swap_credential = MagicMock(side_effect=swap)

        agent._credential_pool = MagicMock()
        agent._credential_pool_entry_id = "fallback-entry"
        agent._fallback_activated = True
        agent.provider = "deepseek"
        agent.model = "deepseek-chat"
        agent.base_url = "https://api.deepseek.com/v1"

        assert agent._restore_primary_runtime() is True
        assert agent._credential_pool is primary_pool
        assert agent._credential_pool_entry_id == "current-entry"
        assert agent.api_key == "current-key"
        primary_pool.select.assert_called_once_with(model=None)
        agent._swap_credential.assert_called_once()

    def test_legacy_restore_rebinds_same_provider_fallback_entry(self):
        """Legacy snapshots have no frozen pool authority; same-provider fallback state is not primary."""

        class _Entry:
            provider = "openrouter"
            id = "primary-entry"
            label = "primary"
            runtime_api_key = "primary-key"
            runtime_base_url = "https://openrouter.ai/api/v1"
            access_token = "primary-key"

        agent = _make_agent(provider="openrouter")
        agent._primary_runtime.pop("credential_pool", None)
        agent._primary_runtime.pop("credential_pool_entry_id", None)
        agent._primary_credential_pool = None
        agent._fallback_activated = True

        fallback_pool = MagicMock()
        fallback_pool.provider = "openrouter"
        agent._credential_pool = fallback_pool
        agent._credential_pool_entry_id = "fallback-entry"
        agent._swap_credential = MagicMock(return_value=True)

        primary_pool = MagicMock()
        primary_pool.provider = "openrouter"
        primary_pool.select.return_value = _Entry()

        with (
            patch("agent.credential_pool.load_pool", return_value=primary_pool) as load_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            assert agent._restore_primary_runtime() is True

        load_pool.assert_called_once()
        primary_pool.select.assert_called_once_with(model=None)
        agent._swap_credential.assert_called_once()
        assert agent._credential_pool is primary_pool

    def test_runtime_snapshot_clone_preserves_opaque_pool_and_copies_mutables(self):
        import threading
        from types import SimpleNamespace

        from agent.primary_runtime_snapshot import clone_primary_runtime_snapshot

        pool = SimpleNamespace(lock=threading.RLock())
        runtime = {
            "credential_pool": pool,
            "credential_pool_entry_id": "primary-entry",
            "request_overrides": {"extra_body": {"reasoning": {"effort": "high"}}},
        }

        cloned = clone_primary_runtime_snapshot(runtime)

        assert cloned is not runtime
        assert cloned["credential_pool"] is pool
        assert cloned["request_overrides"] == runtime["request_overrides"]
        assert cloned["request_overrides"] is not runtime["request_overrides"]

    def test_sparse_legacy_moa_snapshot_restores_through_route_transaction(self):
        from agent import moa_loop, route_binding

        agent = _make_agent()
        runtime = dict(agent._primary_runtime)
        runtime.update({
            "model": "council",
            "provider": "moa",
            "requested_provider": "moa",
            "base_url": "",
            "api_mode": "chat_completions",
        })
        runtime.pop("api_key", None)
        runtime.pop("client_kwargs", None)

        events = []
        with (
            patch.object(moa_loop, "build_moa_facade", side_effect=lambda *_args, **_kwargs: events.append("facade") or object()),
            patch.object(moa_loop, "materialize_moa_slot_runtimes", side_effect=lambda *_args, **_kwargs: events.append("slots")),
        ):
            route_binding.reinstall_runtime_snapshot(agent, runtime)

        assert events == ["facade", "slots"]
        assert agent.provider == "moa"
        assert agent.model == "council"
        assert agent.api_key == ""
        assert agent._client_kwargs == {}
        assert agent._route_client_ready is True

    def test_restore_does_not_attach_wrong_endpoint_pool_absent_from_snapshot(self):
        pool = MagicMock()
        pool.provider = "custom:gemini-no-filter"
        agent = _make_agent(
            provider="gemini-no-filter",
            base_url="https://fallback.example/v1",
        )
        agent._fallback_activated = True
        agent._credential_pool = pool
        agent._swap_credential = MagicMock()
        configured = [(
            "gemini-no-filter",
            {
                "name": "Gemini No Filter",
                "provider_key": "gemini-no-filter",
                "base_url": "https://generativelanguage.googleapis.com/v1beta",
            },
        )]

        with (
            patch("agent.credential_pool._iter_custom_providers", return_value=configured),
            patch("agent.credential_pool.load_pool", return_value=None) as load_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent._credential_pool is None
        load_pool.assert_not_called()
        agent._swap_credential.assert_not_called()




# =============================================================================
# _try_recover_primary_transport()
# =============================================================================

def _make_transport_error(error_type="ReadTimeout"):
    """Create an exception whose type().__name__ matches the given name."""
    cls = type(error_type, (Exception,), {})
    return cls("connection timed out")


class TestTryRecoverPrimaryTransport:


    def test_recovery_restores_request_overrides(self):
        original_overrides = {"extra_body": {"reasoning": {"effort": "medium"}}}
        agent = _make_agent(provider="custom", request_overrides=original_overrides)
        error = _make_transport_error("ReadTimeout")
        agent.request_overrides = {"extra_body": {"fallback_only": True}}

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()), \
             patch("time.sleep"):
            result = agent._try_recover_primary_transport(
                error, retry_count=3, max_retries=3,
            )

        assert result is True
        assert agent.request_overrides == original_overrides
        assert agent.request_overrides is not agent._primary_runtime["request_overrides"]




    def test_skipped_when_already_on_fallback(self):
        agent = _make_agent(provider="custom")
        agent._fallback_activated = True
        error = _make_transport_error("ReadTimeout")

        result = agent._try_recover_primary_transport(
            error, retry_count=3, max_retries=3,
        )
        assert result is False




    def test_allowed_for_nous_anthropic_messages(self):
        """Portal Claude holds a local Anthropic SDK client — rebuild it."""
        agent = _make_agent(
            provider="nous",
            base_url="https://inference-api.nousresearch.com/v1",
        )
        agent.api_mode = "anthropic_messages"
        agent.model = "anthropic/claude-opus-4.8"
        agent._primary_runtime.update({
            "api_mode": "anthropic_messages",
            "model": "anthropic/claude-opus-4.8",
            "provider": "nous",
            "anthropic_api_key": "portal-jwt",
            "anthropic_base_url": "https://inference-api.nousresearch.com/v1",
            "is_anthropic_oauth": False,
        })
        error = _make_transport_error("ReadTimeout")
        rebuilt = MagicMock(name="anthropic-client")

        with (
            patch(
                "agent.anthropic_adapter.build_anthropic_client",
                return_value=rebuilt,
            ),
            patch("time.sleep"),
        ):
            result = agent._try_recover_primary_transport(
                error, retry_count=3, max_retries=3,
            )

        assert result is True
        assert agent._anthropic_client is rebuilt






    def test_survives_rebuild_failure(self):
        """If client rebuild fails, returns False gracefully."""
        agent = _make_agent(provider="custom")
        error = _make_transport_error("ReadTimeout")

        with patch("agent.process_bootstrap.OpenAI", side_effect=Exception("socket error")), \
             patch("time.sleep"):
            result = agent._try_recover_primary_transport(
                error, retry_count=3, max_retries=3,
            )

        assert result is False


# =============================================================================
# Integration: restore_primary_runtime called from run_conversation
# =============================================================================

class TestRestoreInRunConversation:
    """Verify the hook in run_conversation() calls _restore_primary_runtime."""


    def test_full_cycle_fallback_then_restore(self):
        """Simulate: turn 1 activates fallback, turn 2 restores primary."""
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
            provider="custom",
        )

        # Turn 1: activate fallback
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            assert agent._try_activate_fallback() is True

        assert agent._fallback_activated is True
        assert agent.model == "anthropic/claude-sonnet-4"
        assert agent.provider == "openrouter"
        assert agent._fallback_index == 1

        # Turn 2: restore primary
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True

        assert agent._fallback_activated is False
        assert agent._fallback_index == 0
        assert agent.provider == "custom"
        assert agent.base_url == "https://my-llm.example.com/v1"


# =============================================================================
# Rate-limit cooldown gate
# =============================================================================

class TestRateLimitCooldown:
    """Verify _restore_primary_runtime() respects the 60s rate-limit cooldown."""

    def test_restore_blocked_during_cooldown(self):
        """While _rate_limited_until is in the future, restore returns False."""
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback()

        assert agent._fallback_activated is True

        # Manually set cooldown well into the future
        agent._rate_limited_until = deadline_clock() + 60

        result = agent._restore_primary_runtime()
        assert result is False
        assert agent._fallback_activated is True  # still on fallback


    def test_cooldown_set_on_rate_limit_reason(self):
        """_try_activate_fallback with rate_limit reason sets _rate_limited_until."""
        from agent.error_classifier import FailoverReason
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        before = time.monotonic()
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback(reason=FailoverReason.rate_limit)

        assert hasattr(agent, "_rate_limited_until")
        assert agent._rate_limited_until > before + 50  # ~60s from now

    def test_cooldown_not_set_when_already_on_fallback(self):
        """Chain-switching while already on fallback must not reset cooldown."""
        from agent.error_classifier import FailoverReason
        agent = _make_agent(
            fallback_model=[
                {"provider": "openrouter", "model": "model-a"},
                {"provider": "anthropic", "model": "model-b"},
            ],
        )
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            # First call: leaving primary → cooldown should be set
            agent._try_activate_fallback(reason=FailoverReason.rate_limit)
            first_cooldown = getattr(agent, "_rate_limited_until", 0)

            # Second call: already on fallback (provider != primary) → cooldown must not advance
            agent._try_activate_fallback(reason=FailoverReason.rate_limit)
            second_cooldown = getattr(agent, "_rate_limited_until", 0)

        # second call should not have extended the cooldown
        assert second_cooldown == first_cooldown


# =============================================================================
# request_overrides travels through the switch_model snapshot (#75091 seam)
# =============================================================================


class TestSwitchModelRequestOverridesSnapshot:
    """switch_model rebuilds _primary_runtime; it must carry request_overrides
    so a post-switch transport recovery or fallback restore reinstates the
    switched-to identity's overrides, not a stale or empty set."""

    def _switch(self, agent, **kwargs):
        from agent.agent_runtime_helpers import switch_model

        with (
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch(
                "agent.model_metadata.get_model_context_length",
                return_value=128_000,
            ),
        ):
            switch_model(
                agent,
                new_model=kwargs.get("new_model", "gpt-4o"),
                new_provider=kwargs.get("new_provider", "openai"),
                base_url=kwargs.get("base_url", "https://api.openai.com/v1"),
                api_key=kwargs.get("api_key", "sk-test-1234567890"),
            )


    def test_switch_then_recover_restores_current_overrides(self):
        """After /model switch, a transport recovery must reinstate the
        overrides that were live at switch time — not drop them."""
        overrides = {"extra_body": {"reasoning": {"effort": "high"}}}
        agent = _make_agent(provider="custom", request_overrides=overrides)
        self._switch(
            agent,
            new_model="local-model",
            new_provider="custom",
            base_url="https://my-llm.example.com/v1",
        )
        # A fallback activation mid-turn clobbers the live overrides…
        agent.request_overrides = {"extra_body": {"fallback_only": True}}
        error = _make_transport_error("ReadTimeout")
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()), \
             patch("time.sleep"):
            result = agent._try_recover_primary_transport(
                error, retry_count=3, max_retries=3,
            )
        assert result is True
        # …and recovery restores the switch-time snapshot.
        assert agent.request_overrides == overrides

    def test_switch_then_restore_restores_current_overrides(self):
        overrides = {"extra_body": {"reasoning": {"effort": "high"}}}
        agent = _make_agent(provider="custom", request_overrides=overrides)
        self._switch(
            agent,
            new_model="local-model",
            new_provider="custom",
            base_url="https://my-llm.example.com/v1",
        )
        agent._fallback_activated = True
        agent.request_overrides = {"extra_body": {"fallback_only": True}}
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            result = agent._restore_primary_runtime()
        assert result is True
        assert agent.request_overrides == overrides
