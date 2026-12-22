"""Shared parsing and configuration for the reset-remember option.

The option is an opt-in word on the session-reset command (``/reset remember``,
``/new remember``) that runs one structured saving pass before the conversation is
discarded. This module holds the two pieces every surface needs, so the classic
command line, the chat gateway, the terminal interface and the desktop app behave
identically:

- :func:`parse_remember_token` — the leading-word rule. ``remember`` and
  ``--remember`` count only as the FIRST word of the command argument; a later
  occurrence is title text. The remaining text is the new session title, as today.
- :func:`remember_instruction` — the instruction text the saving turn runs: the
  profile's ``sessions.remember_prompt`` when set, else the built-in default.
- :func:`remember_timeout_seconds` — the saving-turn time limit from
  ``sessions.remember_timeout_minutes``.

The word ``remember`` has a second meaning in the confirmation flow ("always
approve"). The two are distinct: this token is a command argument, the
confirmation word is an answer to a prompt. Help text and docs distinguish them;
the parsers never read the token as a confirmation answer.
"""

from __future__ import annotations

from typing import Optional

#: The two spellings of the option token, compared case-insensitively.
REMEMBER_TOKENS = frozenset({"remember", "--remember"})

#: Built-in saving-pass instruction, used when ``sessions.remember_prompt`` is
#: empty so the command works without setup. Names the memory tiers generically;
#: a profile configures its own instruction for its own stores.
DEFAULT_REMEMBER_INSTRUCTION = (
    "This session is about to be reset. Save what should outlive it: durable facts "
    "about the user and the environment to memory, reusable procedures to skills, and "
    "anything else worth keeping to the configured knowledge stores. Then report what "
    "you saved."
)

#: Default saving-turn time limit, minutes.
DEFAULT_REMEMBER_TIMEOUT_MINUTES = 15


def parse_remember_token(args: Optional[str]) -> tuple[bool, str]:
    """Split the leading option token out of a reset-command argument.

    Returns ``(remember, title)``. ``remember`` is True iff the first whitespace-
    separated word of *args* is ``remember`` or ``--remember`` (case-insensitive);
    ``title`` is the remaining text, stripped, and is the new session title. A
    later occurrence of either spelling is title text: ``/new Quarterly remember
    review`` is a plain reset titled ``Quarterly remember review``.
    """
    text = (args or "").strip()
    if not text:
        return False, ""
    first, _, rest = text.partition(" ")
    if first.lower() in REMEMBER_TOKENS:
        return True, rest.strip()
    return False, text


def _sessions_section() -> dict:
    """The profile's live ``sessions`` config section, or {} when unreadable."""
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
        section = cfg.get("sessions")
        return section if isinstance(section, dict) else {}
    except Exception:  # health: allow BLE001 -- best-effort config read: an unreadable profile config falls back to the built-in default
        return {}


def remember_instruction() -> str:
    """The saving-turn instruction: the profile's ``sessions.remember_prompt``
    when it holds a non-empty string, else the built-in default. The instruction
    comes from the owner's profile configuration; nothing a chat user writes may
    reach it."""
    value = _sessions_section().get("remember_prompt")
    if isinstance(value, str) and value.strip():
        return value
    return DEFAULT_REMEMBER_INSTRUCTION


def remember_timeout_seconds() -> float:
    """The saving-turn time limit in seconds, from ``sessions.remember_timeout_minutes``.
    A missing, non-numeric, or non-positive value falls back to the default (15
    minutes)."""
    value = _sessions_section().get("remember_timeout_minutes", DEFAULT_REMEMBER_TIMEOUT_MINUTES)
    try:
        minutes = float(value)
    except (TypeError, ValueError):
        minutes = float(DEFAULT_REMEMBER_TIMEOUT_MINUTES)
    if minutes <= 0:
        minutes = float(DEFAULT_REMEMBER_TIMEOUT_MINUTES)
    return minutes * 60.0
