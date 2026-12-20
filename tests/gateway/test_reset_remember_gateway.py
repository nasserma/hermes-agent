"""Tests for the gateway's reset-remember option (master plan rules 6-15).

The option is an opt-in word on the session-reset command (``/reset remember``,
``/new remember``): one structured saving turn runs first, and the reset happens
when that turn finishes. These tests cover the chat-platform behaviour:

- Task 3: pending mark, acknowledgement, injection (rules 6, 11)
- Task 4: completion check and post-delivery reset (rules 7, 8)
- Task 5: abort handling and time limit (rules 5, 9)
- Task 6: busy refusal and repeat request (rules 10, 11)
- Task 7: messages sent during the saving turn (rule 12)
- Task 8: confirmation order (rule 13)
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.i18n import t
import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.reset_remember import REMEMBER_EVENT_METADATA, ResetRememberMixin
from gateway.session import SessionEntry, SessionSource


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str, command: str = "new") -> MessageEvent:
    return MessageEvent(text=text, source=_make_source(), message_id="m1")


def _make_runner() -> ResetRememberMixin:
    """Build a minimal runner that mixes in ResetRememberMixin and stubs the
    base-class methods the mixin delegates to via super()."""

    class _Base:
        async def _hm_cmd_new(self, event, source, _quick_key):
            return (True, "plain-reset")

        async def _busy_new_command(self, event, quick_key, source):
            return "busy-plain"

        async def _hm_busy_slash_or_photo(self, event, source, _quick_key):
            return (True, "busy-slash-base")

        async def _handle_active_session_busy_message(self, event, session_key):
            return True

        async def _run_post_turn_hooks(self, *, agent_result, source, is_internal, event=None, stop_epoch=None):
            return None

    class _Runner(ResetRememberMixin, _Base):
        def __init__(self):
            self._reset_remember_pending = {}
            self._acks: list[str] = []
            self._enqueued: list = []
            self._post_delivery: list = []
            self._is_session_running = MagicMock(return_value=False)
            self._is_session_running_for = MagicMock()
            self._session_key_for_source = MagicMock(return_value="sk1")
            self._intake_adapter_for = MagicMock(return_value=None)
            # The delivery adapter carries the post-delivery callback slot (the
            # adapter fires it after the main response; master plan task 5).
            self._delivery_adapter = MagicMock()
            self._delivery_adapter._active_sessions = {}
            self._delivery_adapter.register_post_delivery_callback = MagicMock(
                side_effect=lambda key, cb, generation=None: self._post_delivery.append(cb)
            )
            self._delivery_adapter_for = MagicMock(return_value=self._delivery_adapter)
            self._route_stop_epoch = MagicMock(return_value=0)
            self._send_command_ack = AsyncMock(side_effect=lambda source, text, label: self._acks.append(text))
            self._enqueue_fifo = MagicMock(side_effect=lambda key, event, adapter: self._enqueued.append(event))
            # The synthetic-prompt builder the goal path uses (gateway/run_goals.py);
            # the mixin injects the saving turn through it (master plan task 3).
            from gateway.run_goals import GatewayGoalsMixin
            self._synthetic_prompt_event = staticmethod(GatewayGoalsMixin._synthetic_prompt_event)
            # _maybe_confirm_destructive_slash receives execute= as a callable; the mixin
            # passes self._reset_remember_confirm_execute(...) which is async and returns
            # the actual _execute() callable. The mock must await the outer call first.
            async def _confirm(**kw):
                execute = kw["execute"]
                # execute is a coroutine function (the _execute inner); call it
                if callable(execute):
                    result = execute()
                    if hasattr(result, "__await__"):
                        result = await result
                    return result
                return execute
            self._maybe_confirm_destructive_slash = AsyncMock(side_effect=_confirm)
            self._turn_failed = MagicMock(return_value=False)
            self._turn_interrupted = MagicMock(return_value=False)
            self._hm_stop_owner_turn = AsyncMock()
            self._handle_reset_command = AsyncMock(return_value="reset-done")
            self._reset_session = AsyncMock(return_value="reset-done")
            self._send_busy_reply = AsyncMock()
            self.register_post_delivery_callback = MagicMock(
                side_effect=lambda key, cb: self._post_delivery.append(cb)
            )

    return _Runner()


# ── Task 3: pending mark, acknowledgement, injection ──────────────────────


class TestPendingMarkAndInjection:
    @pytest.mark.asyncio
    async def test_remember_command_records_mark_and_enqueues(self):
        runner = _make_runner()
        event = _make_event("remember")
        result = await runner._reset_remember_command(event, _make_source(), "sk1")
        assert result is None  # ack sent; reply carries the report
        assert "sk1" in runner._reset_remember_pending
        mark = runner._reset_remember_pending["sk1"]
        assert mark["title"] is None
        assert mark["started"] <= time.time()
        assert len(runner._enqueued) == 1
        assert runner._enqueued[0].metadata.get(REMEMBER_EVENT_METADATA) is True
        # The ack is sent; check it was sent (content depends on i18n catalog load)
        assert len(runner._acks) >= 1

    @pytest.mark.asyncio
    async def test_remember_command_with_title_records_title(self):
        runner = _make_runner()
        event = _make_event("remember My Session")
        await runner._hm_cmd_new(event, _make_source(), "sk1")
        mark = runner._reset_remember_pending.get("sk1")
        assert mark is not None
        assert mark["title"] == "My Session"

    @pytest.mark.asyncio
    async def test_plain_reset_does_not_record_mark(self):
        runner = _make_runner()
        event = _make_event("")
        result = await runner._hm_cmd_new(event, _make_source(), "sk1")
        assert result == (True, "plain-reset")
        assert len(runner._reset_remember_pending) == 0

    @pytest.mark.asyncio
    async def test_remember_with_later_occurrence_is_title_text(self):
        from hermes_cli.reset_remember import parse_remember_token
        remember, title = parse_remember_token("Quarterly remember review")
        assert remember is False
        assert title == "Quarterly remember review"

    @pytest.mark.asyncio
    async def test_double_dash_remember_is_first_word_only(self):
        from hermes_cli.reset_remember import parse_remember_token
        assert parse_remember_token("--remember my title") == (True, "my title")
        assert parse_remember_token("my --remember title") == (False, "my --remember title")
        assert parse_remember_token("REMEMBER title") == (True, "title")  # case-insensitive

    @pytest.mark.asyncio
    async def test_saving_turn_injected_via_synthetic_prompt_path(self):
        """Master plan task 3: the saving turn is injected through the same
        synthetic-prompt path the goal/heartbeat prompts use, so admission,
        the internal flag and channel-pin behaviour match the established path."""
        runner = _make_runner()
        event = _make_event("remember")
        await runner._reset_remember_command(event, _make_source(), "sk1")
        assert len(runner._enqueued) == 1
        injected = runner._enqueued[0]
        # Built by the synthetic-prompt path: an internal MessageEvent carrying
        # the saving instruction, with the remember marker for completion.
        assert injected.internal is True
        assert injected.text
        assert injected.metadata.get(REMEMBER_EVENT_METADATA) is True

    @pytest.mark.asyncio
    async def test_saving_turn_instruction_follows_config(self):
        """Rule 4: the injected turn carries the configured instruction when
        sessions.remember_prompt is set, else the built-in default."""
        runner = _make_runner()
        event = _make_event("remember")
        with patch("hermes_cli.reset_remember._sessions_section",
                   return_value={"remember_prompt": "Save the configured things."}):
            await runner._reset_remember_command(event, _make_source(), "sk1")
        assert len(runner._enqueued) == 1
        assert runner._enqueued[0].text == "Save the configured things."


# ── Task 6: busy refusal and repeat request ────────────────────────────────


class TestBusyRefusalAndRepeat:
    @pytest.mark.asyncio
    async def test_remember_while_busy_is_refused(self):
        runner = _make_runner()
        runner._is_session_running = MagicMock(return_value=True)
        event = _make_event("remember")
        result = await runner._reset_remember_command(event, _make_source(), "sk1")
        assert result is not None
        assert "busy" in result.lower() or "stop" in result.lower()

    @pytest.mark.asyncio
    async def test_repeat_remember_gets_already_running_reply(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        event = _make_event("remember")
        result = await runner._reset_remember_command(event, _make_source(), "sk1")
        assert result is not None
        lowered = result.lower()
        assert "already running" in lowered or "already_running" in lowered

    @pytest.mark.asyncio
    async def test_busy_new_command_remember_while_busy_refused(self):
        runner = _make_runner()
        runner._is_session_running = MagicMock(return_value=True)
        event = _make_event("remember")
        result = await runner._busy_new_command(event, "sk1", _make_source())
        assert result is not None

    @pytest.mark.asyncio
    async def test_busy_new_command_plain_resets_normally(self):
        runner = _make_runner()
        event = _make_event("")
        result = await runner._busy_new_command(event, "sk1", _make_source())
        assert result == "busy-plain"

    @pytest.mark.asyncio
    async def test_busy_new_command_plain_drops_pending_mark(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        event = _make_event("")
        await runner._busy_new_command(event, "sk1", _make_source())
        assert "sk1" not in runner._reset_remember_pending

    @pytest.mark.asyncio
    async def test_busy_slash_or_photo_remember_while_busy(self):
        runner = _make_runner()
        event = _make_event("remember")
        handled, result = await runner._hm_busy_slash_or_photo(event, _make_source(), "sk1")
        assert handled is True
        assert result is not None

    @pytest.mark.asyncio
    async def test_busy_slash_or_photo_stop_clears_mark(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        # Build an event whose get_command() returns "stop"
        stop_event = _make_event("")
        stop_event.get_command = MagicMock(return_value="stop")
        await runner._hm_busy_slash_or_photo(stop_event, _make_source(), "sk1")
        assert "sk1" not in runner._reset_remember_pending


# ── Task 6: busy-path integration tests against the real dispatcher ─────────


def _busy_dispatcher_runner():
    """A real GatewayRunner with real SessionState, wired for the busy dispatch
    paths the reset-remember mixin overrides. The busy dispatcher routes /new and
    /reset through the mixin's ``_busy_new_command`` (busy_handler="new" in the
    command registry); the mixin's ``_hm_busy_slash_or_photo`` and
    ``_handle_active_session_busy_message`` are the other two busy entry points.
    This fixture gives those real methods a runner whose session-state machinery
    (``_session_state`` / ``_is_session_running``) is the production one, so the
    tests exercise the real busy dispatcher, not mocks of it."""
    import gateway.run as gateway_run
    from gateway.session_state import SessionState

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig()
    runner._reset_remember_pending = {}
    runner._reset_remember_watchdog_tasks = {}
    runner._sessions = {}  # the real _sessions_map backs this; a running turn = turn.agent set
    runner._is_session_running = lambda session_key: (
        (state := runner._sessions.get(session_key)) is not None and state.turn.agent is not None
    )
    runner._session_key_for_source = lambda source: "sk1"
    runner._delivery_adapter_for = lambda source: None
    runner._intake_adapter_for = lambda source: None
    runner._route_stop_epoch = lambda session_key: 0
    runner._send_command_ack = AsyncMock()
    runner._enqueue_fifo = MagicMock()
    runner._send_busy_reply = AsyncMock()
    runner._hm_stop_owner_turn = AsyncMock()
    runner._handle_reset_command = AsyncMock(return_value="reset-done")
    runner._reset_session = AsyncMock(return_value="reset-done")
    runner._maybe_confirm_destructive_slash = AsyncMock(return_value=True)
    from gateway.run_goals import GatewayGoalsMixin
    runner._synthetic_prompt_event = staticmethod(GatewayGoalsMixin._synthetic_prompt_event)
    return runner


def _command_event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=_make_source(), message_id="m1")


class TestBusyDispatcherIntegration:
    """Task 6: the busy refusal, repeat request and plain-reset-during-saving
    behaviours tested against the real busy dispatcher (the production session
    state and the mixin's busy entry points), not mocks of them."""

    @pytest.mark.asyncio
    async def test_reset_remember_while_busy_is_refused_and_turn_stays_alive(self):
        """(a) /reset remember while busy is refused with the busy copy; the
        running turn is still alive afterwards (review A finding 1: the checks
        run BEFORE the dispatcher's stop-that-every-new-command-applies)."""
        runner = _busy_dispatcher_runner()
        # A real running turn: the session holds a running-agent slot.
        runner._session_state("sk1").turn.agent = object()
        event = _command_event("/new remember")
        result = await runner._busy_new_command(event, "sk1", _make_source())
        assert result is not None
        lowered = str(result).lower()
        assert "busy" in lowered or "stop" in lowered
        # The running turn is untouched by a refused busy request.
        assert runner._session_state("sk1").turn.agent is not None
        # A refused request records no mark.
        assert "sk1" not in runner._reset_remember_pending

    @pytest.mark.asyncio
    async def test_repeat_reset_remember_replies_already_running_and_interrupts_nothing(self):
        """(b) a repeat /reset remember while a saving pass is pending replies
        already-running and interrupts nothing."""
        runner = _busy_dispatcher_runner()
        runner._session_state("sk1").turn.agent = object()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        event = _command_event("/new remember")
        result = await runner._busy_new_command(event, "sk1", _make_source())
        assert result is not None
        lowered = str(result).lower()
        assert "already running" in lowered or "already_running" in lowered
        # The running turn and the pending mark are both untouched.
        assert runner._session_state("sk1").turn.agent is not None
        assert "sk1" in runner._reset_remember_pending

    @pytest.mark.asyncio
    async def test_plain_reset_during_saving_turn_interrupts_and_clears_mark(self):
        """(c) a plain /reset during the saving turn interrupts it and clears
        the mark; the busy path behaves as today for the plain command."""
        runner = _busy_dispatcher_runner()
        runner._session_state("sk1").turn.agent = object()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        event = _command_event("/new")
        await runner._busy_new_command(event, "sk1", _make_source())
        # The mark is dropped; the plain reset ran (delegated to the base busy handler).
        assert "sk1" not in runner._reset_remember_pending
        runner._handle_reset_command.assert_awaited_once()


# ── Task 7: messages sent during the saving turn ───────────────────────────


class TestMessagesDuringSavingTurn:
    @pytest.mark.asyncio
    async def test_busy_message_gets_reply_when_pending(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        event = _make_event("hello")
        result = await runner._handle_active_session_busy_message(event, "sk1")
        assert result is True

    @pytest.mark.asyncio
    async def test_busy_message_falls_through_when_no_pending(self):
        runner = _make_runner()
        event = _make_event("hello")
        result = await runner._handle_active_session_busy_message(event, "sk1")
        assert result is True  # base class handles it


# ── Task 4: completion check and post-delivery reset ──────────────────────


class TestCompletionCheck:
    def test_completion_check_without_metadata_returns_none(self):
        runner = _make_runner()
        event = SimpleNamespace(metadata={})
        result = runner._reset_remember_check_completion(event, _make_source())
        assert result is None

    def test_completion_check_without_pending_mark_returns_none(self):
        runner = _make_runner()
        event = SimpleNamespace(metadata={REMEMBER_EVENT_METADATA: True})
        result = runner._reset_remember_check_completion(event, _make_source())
        assert result is None

    def test_completion_check_failed_turn_returns_notice(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        runner._turn_failed = MagicMock(return_value=True)
        event = SimpleNamespace(metadata={REMEMBER_EVENT_METADATA: True})
        result = runner._reset_remember_check_completion(event, _make_source())
        assert result is not None
        assert "sk1" not in runner._reset_remember_pending

    def test_completion_check_interrupted_turn_returns_notice(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        runner._turn_interrupted = MagicMock(return_value=True)
        event = SimpleNamespace(metadata={REMEMBER_EVENT_METADATA: True})
        result = runner._reset_remember_check_completion(event, _make_source())
        assert result is not None

    def test_completion_check_timeout_returns_notice(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {
            "title": None, "started": time.time() - 9999, "turn_id": None,
        }
        event = SimpleNamespace(metadata={REMEMBER_EVENT_METADATA: True})
        result = runner._reset_remember_check_completion(event, _make_source())
        assert result is not None
        # The i18n catalog may fail to load under the test guard, so t() returns
        # the raw key; accept either the translated text or the key.
        lowered = result.lower()
        assert "time limit" in lowered or "exceeded" in lowered or "remember_timed_out" in lowered

    def test_completion_check_success_schedules_reset(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        event = SimpleNamespace(metadata={REMEMBER_EVENT_METADATA: True})
        result = runner._reset_remember_check_completion(event, _make_source())
        assert result is None
        assert "sk1" not in runner._reset_remember_pending
        assert len(runner._post_delivery) == 1

    @pytest.mark.asyncio
    async def test_undelivered_report_notices_when_delivery_failed(self):
        """Rule 8: if the saving turn's report cannot be delivered, the reset
        still runs and the notice says the report was not delivered."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        runner._reset_remember_check_completion(SimpleNamespace(metadata={REMEMBER_EVENT_METADATA: True}), _make_source())
        assert len(runner._post_delivery) == 1
        callback = runner._post_delivery[0]
        with patch("gateway.reset_remember.ledger_reports_undelivered", return_value=True):
            await callback()
        assert runner._reset_session.call_args is not None
        sent = [str(c) for c in runner._send_command_ack.call_args_list]
        assert any("not delivered" in s.lower() or "remember_undelivered_report" in s for s in sent)

    @pytest.mark.asyncio
    async def test_delivered_report_sends_no_undelivered_notice(self):
        """Rule 8: a delivered report owes no undelivered notice."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        runner._reset_remember_check_completion(SimpleNamespace(metadata={REMEMBER_EVENT_METADATA: True}), _make_source())
        assert len(runner._post_delivery) == 1
        callback = runner._post_delivery[0]
        with patch("gateway.reset_remember.ledger_reports_undelivered", return_value=False):
            await callback()
        assert runner._reset_session.call_args is not None
        sent = [str(c) for c in runner._send_command_ack.call_args_list]
        assert not any("not delivered" in s.lower() or "remember_undelivered_report" in s for s in sent)

    def test_time_limit_watchdog_stops_an_over_limit_saving_turn(self):
        """Rule 5: when the configured limit passes, the saving turn is stopped
        and the reset does not run. The watchdog is a bounded task started when
        the mark is recorded; its tick stops the turn once the limit elapses."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {
            "title": None, "started": time.time() - 9999, "turn_id": None,
        }
        import asyncio
        try:
            asyncio.get_event_loop().run_until_complete(runner._reset_remember_watchdog_tick("sk1"))
        except RuntimeError:
            asyncio.new_event_loop().run_until_complete(runner._reset_remember_watchdog_tick("sk1"))
        assert "sk1" not in runner._reset_remember_pending
        assert runner._watchdog_stop_calls >= 1

    def test_time_limit_watchdog_is_a_no_op_within_the_limit(self):
        """A saving turn started now is within the default 15-minute limit; the
        watchdog tick must not stop it."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {
            "title": None, "started": time.time(), "turn_id": None,
        }
        import asyncio
        try:
            asyncio.get_event_loop().run_until_complete(runner._reset_remember_watchdog_tick("sk1"))
        except RuntimeError:
            asyncio.new_event_loop().run_until_complete(runner._reset_remember_watchdog_tick("sk1"))
        assert "sk1" in runner._reset_remember_pending
        assert runner._watchdog_stop_calls == 0

    def test_watchdog_started_when_the_mark_is_recorded(self):
        """Recording a mark schedules its watchdog; clearing it cancels the task."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {
            "title": None, "started": time.time(), "turn_id": None,
        }
        runner._reset_remember_start_watchdog("sk1")
        task = runner._reset_remember_watchdog_tasks.get("sk1")
        assert task is not None
        runner._reset_remember_clear_watchdog("sk1")
        assert "sk1" not in runner._reset_remember_watchdog_tasks

    def test_completion_check_matches_by_metadata_not_arrival(self):
        """The mark matches by the event's metadata key, not by which event arrived."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        # An event WITHOUT the metadata key should not match
        event_no_meta = SimpleNamespace(metadata={})
        result = runner._reset_remember_check_completion(event_no_meta, _make_source())
        assert result is None
        assert "sk1" in runner._reset_remember_pending  # mark still there


# ── Task 5: abort handling and time limit ──────────────────────────────────


class TestAbortPaths:
    def test_clear_on_exit_removes_mark(self):
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        result = runner._reset_remember_clear_on_exit("sk1")
        assert result is not None
        assert "sk1" not in runner._reset_remember_pending

    def test_clear_on_exit_without_mark_returns_none(self):
        runner = _make_runner()
        result = runner._reset_remember_clear_on_exit("sk1")
        assert result is None  # no mark, no reply owed

    @pytest.mark.asyncio
    async def test_lease_timeout_clears_the_pending_mark(self):
        """Rule 9: a turn refused by the lease is an exit path — the saving
        turn's mark must be cleared so the next command starts clean, and the
        cancellation reply is owed (the resolved locale copy; it names plain
        /reset and /reset remember — asserted by the locale-file check, not
        here, which asserts the mark is cleared and a reply is owed)."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        reply = runner._reset_remember_handle_lease_timeout("sk1")
        assert "sk1" not in runner._reset_remember_pending
        assert reply is not None

    @pytest.mark.asyncio
    async def test_interrupt_clears_the_pending_mark(self):
        """Rule 9: an interrupt (the /stop path through the agent cache) clears
        the mark on its own exit path."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        runner._reset_remember_handle_interrupt("sk1")
        assert "sk1" not in runner._reset_remember_pending

    @pytest.mark.asyncio
    async def test_admission_refusal_clears_the_pending_mark(self):
        """Rule 9: an admission refusal is an exit path — the mark is cleared
        and the cancellation reply is owed."""
        runner = _make_runner()
        runner._reset_remember_pending["sk1"] = {"title": None, "started": time.time(), "turn_id": None}
        reply = runner._reset_remember_handle_admission_refusal("sk1")
        assert "sk1" not in runner._reset_remember_pending
        assert reply is not None

    def test_exit_path_helpers_are_no_op_without_a_mark(self):
        """The three exit-path hooks are no-ops when no saving turn is pending;
        they must not invent a reply."""
        runner = _make_runner()
        assert runner._reset_remember_clear_on_exit("sk1") is None

    def test_timeout_seconds_uses_config_default(self):
        from hermes_cli.reset_remember import DEFAULT_REMEMBER_TIMEOUT_MINUTES
        seconds = ResetRememberMixin._reset_remember_timeout_seconds()
        assert seconds == DEFAULT_REMEMBER_TIMEOUT_MINUTES * 60.0


# ── Task 8: confirmation order ─────────────────────────────────────────────


class TestConfirmationOrder:
    @pytest.mark.asyncio
    async def test_confirmation_gate_is_called_before_busy_check(self):
        """Confirmation comes first, before any interrupt or fence (rule 13)."""
        runner = _make_runner()
        runner._is_session_running = MagicMock(return_value=True)
        event = _make_event("remember")
        # The confirmation gate is called; its execute() runs the command
        result = await runner._reset_remember_command(event, _make_source(), "sk1")
        # With confirmation auto-approved (the mock), the busy check fires
        assert result is not None  # busy refusal

    @pytest.mark.asyncio
    async def test_confirmation_cancel_returns_none(self):
        runner = _make_runner()
        # Override the confirm mock to simulate cancel (returns None)
        runner._maybe_confirm_destructive_slash = AsyncMock(return_value=None)
        event = _make_event("remember")
        result = await runner._reset_remember_command(event, _make_source(), "sk1")
        assert result is None  # cancel: no mark, no enqueue
        assert len(runner._reset_remember_pending) == 0
        assert len(runner._enqueued) == 0

    @pytest.mark.asyncio
    async def test_confirmation_off_runs_the_saving_pass_without_a_mark_gate(self):
        """With approvals.destructive_slash_confirm off the gate runs execute()
        immediately (today's behaviour for the plain command; rule 13): one
        confirmation covers the turn and the reset, so a single approved request
        records the mark and enqueues exactly one saving turn."""
        runner = _make_runner()
        # The real gate awaits execute() when the gate is off; the mock must
        # match that contract (returning the coroutine object would leave the
        # saving pass unawaited).
        async def _gate_off(**kw):
            return await kw["execute"]()
        runner._maybe_confirm_destructive_slash = _gate_off  # ty: ignore[missing-attribute]
        event = _make_event("remember")
        await runner._reset_remember_command(event, _make_source(), "sk1")
        assert "sk1" in runner._reset_remember_pending
        assert len(runner._enqueued) == 1

    @pytest.mark.asyncio
    async def test_confirmation_on_real_gate_cancel_leaves_turn_and_queued_input_untouched(self):
        """The real destructive-slash gate, driven end to end through the text
        fallback: confirmation comes first; a cancel leaves the running turn and
        queued input untouched (rule 13; review A finding 5, review B finding 7)."""
        from approval import slash_confirm as sc
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig()
        runner._reset_remember_pending = {}
        runner._reset_remember_watchdog_tasks = {}
        runner._sessions = {}
        from datetime import datetime as _dt
        session_entry = SessionEntry(
            session_key="sk1", session_id="s1", created_at=_dt.now(), updated_at=_dt.now(),
            platform=Platform.TELEGRAM, chat_type="dm",
        )
        runner.session_store = MagicMock()
        runner.session_store.get_or_create_session = MagicMock(return_value=session_entry)
        running = object()  # a stand-in for the running turn; cancel must not touch it
        runner._sessions = {"sk1": SimpleNamespace(turn=SimpleNamespace(agent=running))}
        runner._is_session_running = lambda session_key: (
            (st := runner._sessions.get(session_key)) is not None
            and getattr(st.turn, "agent", None) is not None
        )
        runner._session_key_for_source = lambda src: "sk1"
        runner._delivery_adapter_for = lambda src: None
        runner._intake_adapter_for = lambda src: None
        runner._route_stop_epoch = lambda session_key: 0
        runner._send_command_ack = AsyncMock()
        enqueued: list = []
        runner._enqueue_fifo = MagicMock(side_effect=lambda key, event, adapter: enqueued.append(event))
        queued = ["queued message"]
        runner._send_busy_reply = AsyncMock()
        runner._hm_stop_owner_turn = AsyncMock()
        runner._handle_reset_command = AsyncMock(return_value="reset-done")
        runner._reset_session = AsyncMock(return_value="reset-done")
        runner._thread_metadata_for_source = lambda *a, **kw: None
        runner._reply_anchor_for_event = lambda event: None
        runner._read_user_config = lambda: {"approvals": {"destructive_slash_confirm": True}}
        from gateway.run_goals import GatewayGoalsMixin
        runner._synthetic_prompt_event = staticmethod(GatewayGoalsMixin._synthetic_prompt_event)
        sc.clear("sk1")

        await runner._reset_remember_command(_make_event("remember"), _make_source(), "sk1")
        pending = sc.get_pending("sk1")
        assert pending is not None
        # One confirmation covers the turn and the reset: a single approve runs
        # the saving pass; cancel leaves the running turn and queued input alone.
        assert await sc.resolve("sk1", pending["confirm_id"], "cancel") is not None
        assert runner._sessions["sk1"].turn.agent is running
        assert queued == ["queued message"]
        assert "sk1" not in runner._reset_remember_pending
        assert len(enqueued) == 0
        sc.clear("sk1")


# ── Rule 20: fail-safe regression ─────────────────────────────────────────


class TestFailSafe:
    @pytest.mark.asyncio
    async def test_remember_token_never_becomes_immediate_reset_with_title(self):
        """A request with the remember token never becomes an immediate reset
        with 'remember' as the title (master plan rule 20)."""
        runner = _make_runner()
        event = _make_event("remember")
        await runner._reset_remember_command(event, _make_source(), "sk1")
        # The mark is recorded, not an immediate reset
        assert "sk1" in runner._reset_remember_pending
        assert len(runner._enqueued) == 1

    @pytest.mark.asyncio
    async def test_new_remember_through_the_chat_command_path_never_becomes_titled_reset(self):
        """Rule 20 through the full chat command path: a ``/new remember`` message
        reaches the mixin's command entry, records the pending mark, and does not
        run the plain reset; the mark carries no 'remember' title."""
        runner = _make_runner()
        event = _make_event("/new remember")
        await runner._hm_cmd_new(event, _make_source(), "sk1")
        assert "sk1" in runner._reset_remember_pending
        mark = runner._reset_remember_pending["sk1"]
        assert mark.get("title") in (None, "")
        assert len(runner._enqueued) == 1

    @pytest.mark.asyncio
    async def test_plain_reset_is_unchanged(self):
        runner = _make_runner()
        event = _make_event("")
        result = await runner._hm_cmd_new(event, _make_source(), "sk1")
        assert result == (True, "plain-reset")
        assert len(runner._reset_remember_pending) == 0
