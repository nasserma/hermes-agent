"""Chat-platform support for the reset-remember option (master plan rules 6-15).

The option is an opt-in word on the session-reset command (``/reset remember``,
``/new remember``): one structured saving turn runs first, and the reset happens
when that turn finishes. This module holds the gateway-side pieces:

- ``parse_remember_command`` — the leading-word rule applied to a chat command's
  argument text (shared with the classic CLI through ``hermes_cli.reset_remember``).
- ``ResetRememberMixin`` — the pending mark, acknowledgement, the injected
  saving turn, completion detection, the post-delivery reset, and the abort
  paths. Mixed into the gateway runner alongside the existing run mixins.

The mark lives in memory only (master plan rule 14: a restart loses it and no
reset happens). The saving turn is an ordinary turn in the old session; its
report stays searchable after the reset (rule 15).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from agent.i18n import t
from hermes_cli.reset_remember import parse_remember_token, remember_instruction

#: Metadata key marking the injected saving turn (checked at completion).
REMEMBER_EVENT_METADATA = "reset_remember"


def ledger_reports_undelivered(session_key: str) -> bool:
    """Whether the delivery ledger still owes an undelivered reply for the session
    (rule 8: the reset notice says the saving pass report was not delivered).

    Reads the delivery ledger's obligation states; a session whose rows are all
    delivered owes nothing. Best-effort: a store that cannot be read reports
    nothing undelivered, so the notice never fires on a ledger outage.
    """
    try:
        from gateway.delivery_ledger import pending_resume_sessions
        return session_key in pending_resume_sessions()
    except Exception:  # health: allow BLE001 -- best-effort ledger read: an unreadable ledger reports nothing undelivered, so the notice never fires on an outage
        return False


class ResetRememberMixin:
    """Gateway-runner mixin: the chat-platform half of the reset-remember option."""

    # In-memory pending marks, keyed by session key. Not persisted (rule 14).
    _reset_remember_pending: dict = {}

    # ── Command entry ─────────────────────────────────────────────────────

    async def _hm_cmd_new(self, event, source, _quick_key):
        """The /new (alias /reset) command handler: plain reset as today, or the
        remember option when its leading token is present (rules 1, 6).

        This mixin sits before ``GatewayInboundMixin`` in the runner's MRO, so the
        plain path delegates to the untouched inbound handler via ``super()`` rather
        than duplicating its body (fence, telegram lobby, plugin-turn join, confirm).
        """
        remember, _title = parse_remember_token(event.get_command_args() or "")
        if remember:
            return await self._reset_remember_command(event, source, _quick_key)
        return await super()._hm_cmd_new(event, source, _quick_key)  # ty: ignore[missing-attribute]

    async def _reset_remember_command(self, event, source, _quick_key):
        """/reset remember on a chat platform: acknowledge, mark, inject the
        saving turn; the reset runs when that turn finishes (rules 6-9).

        The confirmation gate owns the full confirm-or-run decision: it runs
        ``execute()`` immediately when the gate is off, runs it via the button
        callback when the user confirms, and returns the cancellation message
        when the user cancels. Returning the gate's result directly avoids the
        double execution that a ``confirmed is None`` check + fall-through would
        cause (the gate already ran ``execute`` in the off and text-fallback
        paths).
        """
        from gateway.session_ingress_burst import fence_held_burst
        if (adapter := self._intake_adapter_for(source)) is not None:  # ty: ignore[missing-attribute]
            fence_held_burst(adapter, adapter._event_session_key(event), self._route_stop_epoch(_quick_key))  # ty: ignore[missing-attribute]
        session_key = _quick_key
        if self._reset_remember_pending.get(session_key) is not None:
            # Rule 11: a second request while a saving turn is pending replies
            # that it is already running and interrupts nothing.
            return t("gateway.reset.remember_already_running")
        # Rule 13: confirmation comes first, before any interrupt or fence; one
        # confirmation covers the turn and the reset. Cancel leaves the running
        # turn and queued input untouched.
        return await self._maybe_confirm_destructive_slash(  # ty: ignore[missing-attribute]
            event=event, command="new", title="/new",
            detail=t("gateway.confirm.detail_new"),
            execute=self._reset_remember_confirm_execute(event, source, _quick_key),
        )

    async def _reset_remember_after_confirmation(self, event, source, _quick_key):
        """The post-confirmation body: refusal when busy, then the mark, the
        acknowledgement and the injected saving turn (rules 6, 10)."""
        session_key = _quick_key
        # Rule 10: refused while the session is busy — the message names plain
        # /reset as the reset without it and /reset remember as the retry.
        if await self._reset_remember_session_busy(_quick_key):
            return t("gateway.reset.remember_busy")
        # Rule 6: acknowledge, record the mark, inject one saving turn. The
        # mark carries the title from the command's remaining text (the same
        # text the classic CLI records), so the reset can title the new session.
        _remember, title = parse_remember_token(event.get_command_args() or "")
        self._reset_remember_pending[session_key] = {
            "title": title or None, "started": time.time(), "turn_id": None,
        }
        self._reset_remember_start_watchdog(session_key)  # rule 5: the limit is enforced while the turn runs
        await self._send_command_ack(source, t("gateway.reset.remember_queued"), "new")  # ty: ignore[missing-attribute]
        adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]
        # Inject the saving turn through the synthetic-prompt path the goal and
        # heartbeat prompts use (master plan task 3), so admission, the internal
        # flag and channel-pin behaviour match the established path. The marker
        # rides on the event's metadata; completion matches by it (rule 7).
        inject = self._synthetic_prompt_event(source, remember_instruction(), internal=True)  # ty: ignore[missing-attribute]
        inject.metadata = dict(getattr(inject, "metadata", None) or {})
        inject.metadata[REMEMBER_EVENT_METADATA] = True
        self._enqueue_fifo(_quick_key, inject, adapter)  # ty: ignore[missing-attribute]
        return None  # the ack was sent; the saving turn's reply carries the report

    def _reset_remember_confirm_execute(self, event, source, _quick_key):
        """The execute callable for the confirmation gate: the base gate does
        ``await execute()``, so this returns the async callable, not a coroutine.
        It runs the post-confirmation body, not the whole command, so the gate
        is not re-entered."""
        async def _execute():
            return await self._reset_remember_after_confirmation(event, source, _quick_key)
        return _execute

    async def _reset_remember_session_busy(self, _quick_key: str) -> bool:
        """Whether the session has a running agent turn (the busy path's own
        view; the dispatcher's guard is the authority for the plain command)."""
        try:
            return bool(self._is_session_running(_quick_key))  # ty: ignore[missing-attribute]
        except Exception:  # health: allow BLE001 -- busy probe is best-effort: any failure reads as not busy; the dispatcher's guard is the authority
            return False

    async def _hm_busy_slash_or_photo(self, event, source, _quick_key):
        """The busy fast-path entry: the remember checks sit before the stop that
        the dispatcher applies to every ``new`` command (rules 10, 11, review A
        finding 1). ``/reset remember`` while busy is refused; a repeat request
        replies that a saving pass is already running; a plain ``/reset`` during
        a saving turn drops the mark and behaves as today. ``/stop`` clears the
        mark (rule 9)."""
        if (cmd := event.get_command()) is not None:
            if cmd == "new":
                remember, _title = parse_remember_token(event.get_command_args() or "")
                if remember:
                    if self._reset_remember_pending.get(_quick_key) is not None:
                        return True, t("gateway.reset.remember_already_running")
                    return True, t("gateway.reset.remember_busy")
                # Plain /reset during a saving turn: the mark is dropped (rule 11).
                self._reset_remember_pending.pop(_quick_key, None)
                self._reset_remember_clear_watchdog(_quick_key)
            elif cmd == "stop":
                # Rule 9: /stop clears the mark on that exit path itself.
                self._reset_remember_pending.pop(_quick_key, None)
                self._reset_remember_clear_watchdog(_quick_key)
        return await super()._hm_busy_slash_or_photo(event, source, _quick_key)  # ty: ignore[missing-attribute]

    async def _handle_active_session_busy_message(self, event, session_key):
        """Rule 12: each message sent while a saving turn is pending gets an
        immediate reply that it will not be processed and must be sent again
        after the reset. It is not run; the reset body discards queued messages
        without a reply, so each one is acknowledged here instead."""
        if self._reset_remember_pending.get(session_key) is not None:
            adapter = self._delivery_adapter_for(event.source)  # ty: ignore[missing-attribute]
            if adapter is not None:
                await self._send_busy_reply(event, adapter, t("gateway.reset.remember_during_saving"))  # ty: ignore[missing-attribute]
            return True
        return await super()._handle_active_session_busy_message(event, session_key)  # ty: ignore[missing-attribute]

    async def _busy_new_command(self, event, quick_key, source):
        """The busy-path /new entry: ``/reset remember`` while the session is
        busy is refused (rule 10) before the stop the dispatcher applies to
        every ``new`` command; a repeat request gets the already-running
        reply (rule 11) and interrupts nothing. A plain ``/reset`` during a
        saving turn interrupts it and resets at once, dropping the mark.
        """
        remember, _title = parse_remember_token(event.get_command_args() or "")
        if not remember:
            # Plain reset drops any pending mark (rule 11) and behaves as today.
            self._reset_remember_pending.pop(quick_key, None)
            self._reset_remember_clear_watchdog(quick_key)
            return await super()._busy_new_command(event, quick_key, source)  # ty: ignore[missing-attribute]
        if self._reset_remember_pending.get(quick_key) is not None:
            return t("gateway.reset.remember_already_running")
        return t("gateway.reset.remember_busy")

    # ── Completion ────────────────────────────────────────────────────────

    def _reset_remember_check_completion(self, event: Any, source: Any) -> Optional[str]:
        """Complete-or-abort the pending saving turn; return a reply string when
        the mark was settled and a message is owed (rules 7, 9).

        Called from the post-turn path where the finishing turn's own identity
        and result are visible, before the viewer-driven early return: the mark
        matches the turn by identity (the metadata key on the event that opened
        it), not by the event that happened to arrive.
        """
        meta = getattr(event, "metadata", None) or {}
        if not meta.get(REMEMBER_EVENT_METADATA):
            return None
        session_key = self._session_key_for_source(source) if source is not None else None  # ty: ignore[missing-attribute]
        mark = self._reset_remember_pending.pop(session_key, None) if session_key else None
        if session_key:
            self._reset_remember_clear_watchdog(session_key)
        if mark is None:
            return None
        failed = self._turn_failed() or self._turn_interrupted()  # ty: ignore[missing-attribute]
        if failed:
            return t("gateway.reset.remember_not_finished")
        limit = self._reset_remember_timeout_seconds()
        if time.time() - mark["started"] > limit:
            return t("gateway.reset.remember_timed_out")
        # Success: the reset runs as a post-delivery action so the agent's
        # report delivers first (rule 8). If the report cannot be delivered the
        # reset still runs; the notice says so.
        self._reset_remember_schedule_reset(session_key, mark.get("title"), source)
        return None

    def _reset_remember_schedule_reset(self, session_key: Optional[str], title: Optional[str], source: Any = None) -> None:
        """Register the reset as the session's post-delivery action (the goal
        notice pattern): the saving turn's report delivers first, then the reset
        runs; a delivery failure still runs the reset (rule 8).

        The callback is registered on the delivery adapter — the component that
        fires post-delivery callbacks after the main response — not on the
        runner, which has no callback slot of its own. The inline fallback
        covers adapters without the slot (the report still precedes the reset).
        """
        async def _reset_after_delivery() -> Any:
            undelivered = ledger_reports_undelivered(session_key) if session_key else False
            result = await self._reset_remember_perform_reset(session_key, title) if session_key else None
            if undelivered:
                try:
                    await self._send_command_ack(source, t("gateway.reset.remember_undelivered_report"), "new")  # ty: ignore[missing-attribute]
                except Exception:  # health: allow BLE001 S110 -- best-effort notice after the reset already ran (rule 8); a send failure must not mask the reset
                    pass  # the notice is best-effort; the reset already ran (rule 8)
            return result

        adapter = self._delivery_adapter_for(source) if source is not None else None  # ty: ignore[missing-attribute]
        if adapter is not None and hasattr(adapter, "register_post_delivery_callback"):
            generation = None
            active = getattr(adapter, "_active_sessions", {}) or {}
            entry = active.get(session_key)
            if entry is not None:
                generation = getattr(entry, "_hermes_run_generation", None)
            try:
                adapter.register_post_delivery_callback(session_key, _reset_after_delivery, generation=generation)
                return
            except Exception:  # health: allow BLE001 S110 -- the adapter has no usable callback slot; fall through to the inline path, the report still precedes the reset
                pass  # fall through to the inline path; the report still precedes the reset
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(_reset_after_delivery())
            self._reset_remember_fallback_tasks.add(task)
            task.add_done_callback(self._reset_remember_fallback_tasks.discard)
        except RuntimeError:
            asyncio.run(_reset_after_delivery())

    async def _reset_remember_perform_reset(self, session_key: str, title: Optional[str]):
        """Perform the reset body for a completed saving turn (rule 7). The
        reset body is the same function the command handler calls, reached
        through the session key and title rather than a command event (master
        plan task 4). ``source`` is None: the completion path runs after the
        saving turn and the hooks resolve the chat from the session key."""
        return await self._reset_session(None, session_key, title or "")  # ty: ignore[missing-attribute]

    # ── Abort paths (rule 9) ──────────────────────────────────────────────

    async def _run_post_turn_hooks(self, *, agent_result: Any, source: Any, is_internal: bool, event: Any = None, stop_epoch: Optional[int] = None) -> None:
        """Completion check runs first, before the goal/loop bookkeeping and its
        viewer-driven early return (rule 7): the saving turn's own result is
        visible here, and the mark matches by the event's metadata, not by which
        event happened to arrive."""
        reply = self._reset_remember_check_completion(event, source)
        if reply:
            await self._send_command_ack(source, reply, "new")  # ty: ignore[missing-attribute]
        return await super()._run_post_turn_hooks(  # ty: ignore[missing-attribute]
            agent_result=agent_result, source=source, is_internal=is_internal,
            event=event, stop_epoch=stop_epoch,
        )

    def _reset_remember_clear_on_exit(self, session_key: str) -> Optional[str]:
        """Clear the mark on an exit path that is not the post-turn hook: /stop,
        admission failure, lease timeout, interrupt (rule 9; review A finding 2:
        post-turn hooks alone cannot cover these)."""
        reply = self._reset_remember_pending.pop(session_key, None) and t("gateway.reset.remember_not_finished")
        self._reset_remember_clear_watchdog(session_key)
        return reply

    def _reset_remember_handle_lease_timeout(self, session_key: str) -> Optional[str]:
        """Exit path 1: a turn refused by the turn lease (the saving turn never
        started, or its successor was refused). Clears the mark and returns the
        cancellation reply when a mark existed."""
        return self._reset_remember_clear_on_exit(session_key)

    def _reset_remember_handle_interrupt(self, session_key: str) -> Optional[str]:
        """Exit path 2: an interrupt of the running turn (the /stop path through
        the agent cache). Clears the mark; the caller sends the reply (the /stop
        handler already owns its own acknowledgement)."""
        return self._reset_remember_clear_on_exit(session_key)

    def _reset_remember_handle_admission_refusal(self, session_key: str) -> Optional[str]:
        """Exit path 3: an admission refusal of the saved session's turn. Clears
        the mark and returns the cancellation reply when a mark existed."""
        return self._reset_remember_clear_on_exit(session_key)

    # ── Time limit (rule 5) ───────────────────────────────────────────────

    @staticmethod
    def _reset_remember_timeout_seconds() -> float:
        from hermes_cli.reset_remember import remember_timeout_seconds
        return remember_timeout_seconds()

    # Watchdog tasks keyed by session key: a bounded task per pending mark that
    # stops the saving turn once the configured limit elapses (rule 5). The
    # task is created when the mark is recorded and cancelled when the mark is
    # settled; it never outlives its mark.
    _reset_remember_watchdog_tasks: dict = {}
    _reset_remember_fallback_tasks: set = set()
    _watchdog_stop_calls: int = 0

    def _reset_remember_start_watchdog(self, session_key: str) -> None:
        """Schedule the limit watchdog for a pending saving turn. Idempotent per
        session key: an existing live task is kept."""
        existing = self._reset_remember_watchdog_tasks.get(session_key)
        if existing is not None and not existing.done():
            return
        limit = self._reset_remember_timeout_seconds()

        async def _watchdog() -> None:
            try:
                await asyncio.sleep(limit)
            except asyncio.CancelledError:
                return
            await self._reset_remember_watchdog_tick(session_key)

        try:
            task = asyncio.get_running_loop().create_task(_watchdog())
        except RuntimeError:
            return  # no running loop (partial construction in tests): the tick is still drivable
        self._reset_remember_watchdog_tasks[session_key] = task

    async def _reset_remember_watchdog_tick(self, session_key: str) -> None:
        """One watchdog cycle: if the mark is still pending and its start is
        older than the configured limit, stop the saving turn and clear the
        mark; the reset does not run (rule 5). The stop reuses the runner's
        established interrupt mechanism."""
        mark = self._reset_remember_pending.get(session_key)
        if mark is None:
            return
        limit = self._reset_remember_timeout_seconds()
        if time.time() - mark.get("started", 0.0) <= limit:
            return
        self._watchdog_stop_calls += 1
        self._reset_remember_pending.pop(session_key, None)
        self._reset_remember_clear_watchdog(session_key)
        try:
            self._interrupt_running_turn(  # ty: ignore[missing-attribute]
                session_key,
                interrupt_reason="reset-remember time limit",
                invalidation_reason="reset_remember_timeout",
            )
        except Exception:  # health: allow BLE001 S110 -- rule 9: a stop failure must not mask the mark clear
            pass  # a stop failure must not mask the mark clear (rule 9)

    def _reset_remember_clear_watchdog(self, session_key: str) -> None:
        """Cancel and forget the session's watchdog task, if any."""
        task = self._reset_remember_watchdog_tasks.pop(session_key, None)
        if task is not None and not task.done():
            task.cancel()
