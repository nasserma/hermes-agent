"""Tests for the reset-remember option: parsing, config keys, and the classic
command line's save-before-reset behaviour (master plan rules 1, 2, 3, 4, 5, 9,
11, 16; scope: PR 1 — config, parsing, classic CLI).

The chat-platform behaviour lives in tests/gateway/test_reset_remember_chat.py
(PR 2); this file covers the surfaces PR 1 owns.
"""

from __future__ import annotations

import pytest

from hermes_cli.reset_remember import (
    DEFAULT_REMEMBER_INSTRUCTION,
    DEFAULT_REMEMBER_TIMEOUT_MINUTES,
    parse_remember_token,
    remember_instruction,
    remember_timeout_seconds,
)


@pytest.fixture(autouse=True)
def _isolated_hermes_home(tmp_path, monkeypatch):
    """HermesCLI construction reads real home state (interrupted-pull recovery,
    config stamps); isolate every test in this file like the sibling hermes_cli
    tests do."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


# ── Rule 1/2: the leading-word parse rule ────────────────────────────────

@pytest.mark.parametrize("args,expected", [
    # The token counts only as the FIRST word of the argument.
    ("remember", (True, "")),
    ("remember My Title", (True, "My Title")),
    ("--remember My Title", (True, "My Title")),
    ("Remember My Title", (True, "My Title")),  # case-insensitive
    ("--Remember My Title", (True, "My Title")),
    # A later occurrence is title text.
    ("Quarterly remember review", (False, "Quarterly remember review")),
    ("My Title remember", (False, "My Title remember")),
    ("remember remember", (True, "remember")),  # first counts, second is title
    # Unrelated arguments are untouched.
    ("", (False, "")),
    ("My Title", (False, "My Title")),
    ("REMINDER of things", (False, "REMINDER of things")),
    ("remembering things", (False, "remembering things")),  # not a token
])
def test_parse_remember_token_leading_word_rule(args, expected):
    assert parse_remember_token(args) == expected


def test_parse_remember_token_none_args():
    assert parse_remember_token(None) == (False, "")


# ── Rule 4: the built-in default instruction ─────────────────────────────

def test_default_instruction_used_when_config_empty(monkeypatch):
    monkeypatch.setattr("hermes_cli.reset_remember._sessions_section", dict)
    assert remember_instruction() == DEFAULT_REMEMBER_INSTRUCTION


def test_default_instruction_used_when_config_blank(monkeypatch):
    monkeypatch.setattr("hermes_cli.reset_remember._sessions_section",
                        lambda: {"remember_prompt": "   "})
    assert remember_instruction() == DEFAULT_REMEMBER_INSTRUCTION


def test_configured_instruction_used(monkeypatch):
    monkeypatch.setattr("hermes_cli.reset_remember._sessions_section",
                        lambda: {"remember_prompt": "Save the things."})
    assert remember_instruction() == "Save the things."


def test_default_instruction_names_the_memory_tiers():
    # The built-in text must name the tiers generically so the command works
    # without setup (master plan rule 4; outside-audience framing).
    text = DEFAULT_REMEMBER_INSTRUCTION.lower()
    assert "memory" in text
    assert "skill" in text


# ── Rule 5: the time limit ───────────────────────────────────────────────

def test_default_timeout_minutes():
    assert DEFAULT_REMEMBER_TIMEOUT_MINUTES == 15


def test_timeout_seconds_from_config(monkeypatch):
    monkeypatch.setattr("hermes_cli.reset_remember._sessions_section",
                        lambda: {"remember_timeout_minutes": 2})
    assert remember_timeout_seconds() == 120.0


@pytest.mark.parametrize("value", [None, "abc", 0, -5])
def test_timeout_falls_back_on_bad_config(monkeypatch, value):
    monkeypatch.setattr("hermes_cli.reset_remember._sessions_section",
                        lambda: {"remember_timeout_minutes": value})
    assert remember_timeout_seconds() == DEFAULT_REMEMBER_TIMEOUT_MINUTES * 60.0


# ── Config schema: the two keys are known keys, no unknown-key notice ────

def test_config_keys_are_in_default_schema():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    sessions = DEFAULT_CONFIG["sessions"]
    assert sessions["remember_prompt"] == ""
    assert sessions["remember_timeout_minutes"] == 15


def test_config_keys_pass_key_validation():
    from hermes_cli.config import _validate_config_key

    assert _validate_config_key("sessions.remember_prompt")[0] is True
    assert _validate_config_key("sessions.remember_timeout_minutes")[0] is True


def test_unknown_key_still_refused():
    from hermes_cli.config import _validate_config_key

    # ``sessions`` is a schema-defined top-level key on main, so its sub-keys are
    # only first-segment validated; pick a top-level key that is not open.
    assert _validate_config_key("no_such_top_level_key_xyz")[0] is False


# ── Rule 16: classic command line — /new remember queues the saving turn ─

def _make_cli():
    """A HermesCLI with the destructive-slash gate bypassed, mirroring the
    existing new-session tests."""
    import cli as _cli_mod

    cli = _cli_mod.HermesCLI(compact=True, max_turns=1)
    cli._confirm_destructive_slash = lambda *_a, **_kw: "once"
    return cli


def test_new_remember_queues_instruction_and_marks_pending():
    cli = _make_cli()
    queued = []
    cli._pending_input = type("Q", (), {"put": lambda self, item: queued.append(item)})()

    result = cli.process_command("/new remember")

    assert result is True
    assert getattr(cli, "_remember_pending", None) is not None
    assert len(queued) == 1
    assert queued[0] == DEFAULT_REMEMBER_INSTRUCTION


def test_new_remember_uses_configured_instruction(monkeypatch):
    cli = _make_cli()
    queued = []
    cli._pending_input = type("Q", (), {"put": lambda self, item: queued.append(item)})()
    monkeypatch.setattr("hermes_cli.reset_remember._sessions_section",
                        lambda: {"remember_prompt": "Save the configured things."})

    cli.process_command("/new remember")

    assert queued == ["Save the configured things."]


def test_new_remember_title_carries_remaining_text():
    cli = _make_cli()
    cli._pending_input = type("Q", (), {"put": lambda self, item: None})()

    cli.process_command("/new remember My Session")

    mark = cli._remember_pending
    assert mark is not None
    assert mark["title"] == "My Session"


def test_plain_new_unaffected_by_remember_option():
    cli = _make_cli()
    cli._pending_input = type("Q", (), {"put": lambda self, item: None})()
    reset_calls = []
    cli.new_session = lambda silent=False, title=None: reset_calls.append(title)

    cli.process_command("/new")

    assert reset_calls == [None]
    assert getattr(cli, "_remember_pending", None) is None


def test_remember_in_title_position_is_plain_reset():
    # "/new Quarterly remember review" is a plain reset titled
    # "Quarterly remember review" (rule 1: later occurrences are title text).
    cli = _make_cli()
    cli._pending_input = type("Q", (), {"put": lambda self, item: None})()
    reset_calls = []
    cli.new_session = lambda silent=False, title=None: reset_calls.append(title)

    cli.process_command("/new Quarterly remember review")

    assert reset_calls == ["Quarterly remember review"]
    assert getattr(cli, "_remember_pending", None) is None


def test_repeat_remember_does_not_queue_twice():
    # Rule 11: a second /new remember while a saving turn is pending replies
    # that it is already running and queues nothing.
    cli = _make_cli()
    queued = []
    cli._pending_input = type("Q", (), {"put": lambda self, item: queued.append(item)})()

    cli.process_command("/new remember")
    cli.process_command("/new remember")

    assert len(queued) == 1


def test_confirmation_cancel_leaves_nothing_queued():
    cli = _make_cli()
    cli._confirm_destructive_slash = lambda *_a, **_kw: None  # cancelled
    queued = []
    cli._pending_input = type("Q", (), {"put": lambda self, item: queued.append(item)})()

    cli.process_command("/new remember")

    assert queued == []
    assert getattr(cli, "_remember_pending", None) is None


# ── Rule 16 completion: the after-turn hook finishes the reset ───────────

def test_after_turn_hook_resets_when_saving_turn_completed():
    cli = _make_cli()
    reset_calls = []
    cli.new_session = lambda silent=False, title=None: reset_calls.append(title)
    cli._last_turn_interrupted = False
    cli._last_turn_failed = False

    import time
    cli._remember_pending = {"title": "My Session", "started": time.time()}
    cli._maybe_complete_remember_after_turn()

    assert reset_calls == ["My Session"]
    assert cli._remember_pending is None


@pytest.mark.parametrize("flag", ["_last_turn_interrupted", "_last_turn_failed"])
def test_after_turn_hook_reports_when_saving_turn_did_not_finish(flag):
    cli = _make_cli()
    reset_calls = []
    cli.new_session = lambda silent=False, title=None: reset_calls.append(title)
    cli._last_turn_interrupted = False
    cli._last_turn_failed = False
    setattr(cli, flag, True)

    cli._remember_pending = {"title": None, "started": 0.0}
    cli._maybe_complete_remember_after_turn()

    assert reset_calls == []
    assert cli._remember_pending is None


def test_after_turn_hook_times_out_past_limit():
    cli = _make_cli()
    reset_calls = []
    cli.new_session = lambda silent=False, title=None: reset_calls.append(title)
    cli._last_turn_interrupted = False
    cli._last_turn_failed = False

    # The mark started long before the time limit allows.
    cli._remember_pending = {"title": None, "started": 0.0}
    import hermes_cli.reset_remember as rr
    # Simulate an expired limit by moving the mark's start into the past
    # beyond the configured window.
    cli._remember_pending["started"] = -10_000.0
    cli._maybe_complete_remember_after_turn()

    assert reset_calls == []
    assert cli._remember_pending is None


def test_after_turn_hook_noop_without_pending_mark():
    cli = _make_cli()
    cli._maybe_complete_remember_after_turn()  # must not raise


# ── Registry: the command advertises the option ──────────────────────────

def test_registry_advertises_remember():
    from hermes_cli.commands import resolve_command

    cmd = resolve_command("new")
    assert cmd is not None
    assert "remember" in (cmd.args_hint or "")
