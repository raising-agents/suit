#!/usr/bin/env python3
"""
Suit — UserPromptSubmit Hook

Fires before every Claude response. Injects vault protocol reminder
into context when a Suit vault session is detected.

Configure PROJECT_MARKER to match your project directory name.
Always exits 0 — never blocks the response.
"""
from __future__ import annotations

import json
import sys

PROJECT_MARKER = "suit"


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read())
    except (json.JSONDecodeError, OSError):
        sys.exit(0)

    transcript_path = payload.get("transcript_path", "")
    cwd = payload.get("cwd", "")

    if PROJECT_MARKER not in transcript_path and PROJECT_MARKER not in cwd:
        sys.exit(0)

    print(
        "\n⚠ VAULT SESSION ACTIVE\n"
        "Protocol (non-negotiable):\n"
        "  1. Call auto_context(message) FIRST — always, every turn.\n"
        "  2. Pull get_card(ID) for any card worth quoting.\n"
        "  3. Call behavior_report(response=\"<draft>\") LAST.\n"
        "Never answer vault questions from model priors. Vault wins.",
        end="",
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
