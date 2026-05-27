#!/usr/bin/env python3
"""
Suit — Stop Hook

Fires after every Claude response. Reads the session transcript,
extracts vault tool calls and response text, computes trust score,
and prints a colored Vault Audit block to the terminal.

Claude's response stays clean — this block is a separate terminal print.

Configure MCP_NAME to match your server registration in setup.py.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MCP_NAME = "suit"
MCP_PREFIX = f"mcp__{MCP_NAME}__"

VAULT_TOOLS = {
    "auto_context", "brief", "trace", "get_related", "why",
    "get_card", "check_alignment", "open_questions", "search",
    "explore", "file_wiki", "behavior_report", "lint", "visualize",
}

R      = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
CYAN   = "\033[36m"
BCYAN  = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
WHITE  = "\033[97m"
GRAY   = "\033[2;37m"

W = 62


def _score_color(score: float) -> str:
    if score >= 0.80:
        return GREEN
    if score >= 0.55:
        return YELLOW
    return RED


def _level_color(level: str) -> str:
    return {
        "VERIFIED":  "\033[1;42;97m",
        "HIGH":      "\033[1;92m",
        "MODERATE":  "\033[1;93m",
        "LOW":       "\033[1;91m",
        "UNTRUSTED": "\033[1;41;97m",
    }.get(level, WHITE)


def _bar(score: float) -> str:
    filled = round(score * 5)
    c = _score_color(score)
    return f"{c}{'▓' * filled}{R}{GRAY}{'░' * (5 - filled)}{R}"


def _box_top(title: str) -> str:
    n = W - 8 - len(title)
    return f"{CYAN}╔══ {BOLD}{BCYAN}{title}{R}{CYAN} {'═' * max(n, 2)}══╗{R}"


def _box_bot() -> str:
    return f"{CYAN}╚{'═' * (W - 2)}╝{R}"


def _box_sep() -> str:
    return f"{CYAN}║{DIM}{'─' * (W - 2)}{R}{CYAN}║{R}"


def _row(text: str = "") -> str:
    return f"{CYAN}║{R}  {text}"


def base_name(tool_name: str) -> str:
    return tool_name.removeprefix(MCP_PREFIX)


def load_transcript(transcript_path: str) -> list[dict]:
    path = Path(transcript_path)
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def extract_last_turn(events: list[dict]) -> tuple[list[tuple[str, dict]], str]:
    last_user_idx = -1
    for i, ev in enumerate(events):
        msg = ev.get("message", {})
        if isinstance(msg, dict) and msg.get("role") == "user":
            if not ev.get("isSidechain", False):
                last_user_idx = i

    if last_user_idx == -1:
        return [], ""

    tool_calls: list[tuple[str, dict]] = []
    response_text = ""

    for ev in events[last_user_idx + 1:]:
        if ev.get("isSidechain", False):
            continue
        msg = ev.get("message", {})
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                tool_calls.append((block.get("name", ""), block.get("input", {})))
            elif block.get("type") == "text":
                response_text += block.get("text", "")

    return tool_calls, response_text


def load_vault_index() -> dict:
    vault = ROOT / "vault"
    index: dict = {}
    for md_file in vault.rglob("*.md"):
        if md_file.name.startswith("_"):
            continue
        try:
            text = md_file.read_text(encoding="utf-8")
        except OSError:
            continue
        if not text.startswith("---"):
            continue
        try:
            end = text.index("---", 3)
        except ValueError:
            continue
        fm_text = text[3:end].strip()
        body = text[end + 3:].strip()
        fm: dict = {}
        for line in fm_text.splitlines():
            if ":" in line:
                key, _, val = line.partition(":")
                fm[key.strip()] = val.strip().strip('"')
        card_id = fm.get("id", "")
        if not card_id:
            continue
        index[card_id] = {
            "id": card_id,
            "type": fm.get("type", "unknown"),
            "confidence": fm.get("confidence", "medium"),
            "body": body,
            "path": str(md_file),
        }
    return index


def render_behavior_contract(vault_calls: list[tuple[str, dict]]) -> list[str]:
    rows = []
    if not vault_calls:
        rows.append(_row(f"{YELLOW}⚠  no vault tools called{R}"))
        return rows

    first = vault_calls[0][0]
    auto_first = first == "auto_context"
    auto_called = any(n == "auto_context" for n, _ in vault_calls)
    get_card_calls = [(n, i) for n, i in vault_calls if n == "get_card"]

    if auto_first:
        rows.append(_row(f"{GREEN}✓{R}  auto_context first"))
    elif auto_called:
        rows.append(_row(f"{RED}✗{R}  auto_context not first {GRAY}(first: {first}){R}"))
    else:
        rows.append(_row(f"{RED}✗{R}  {RED}auto_context SKIPPED{R} {GRAY}(first: {first}){R}"))

    if get_card_calls:
        ids = ", ".join(
            f"{BOLD}{i.get('card_id', '?')}{R}" for _, i in get_card_calls
        )
        rows.append(_row(f"{GREEN}✓{R}  get_card ×{BOLD}{len(get_card_calls)}{R}: {ids}"))
    else:
        rows.append(_row(f"{YELLOW}~{R}  get_card not called {GRAY}— summary tools only{R}"))

    chain = []
    for name, inp in vault_calls[:10]:
        if name == "get_card":
            cid = inp.get("card_id", "?")
            chain.append(f"get_card({BOLD}{cid}{R})")
        elif name in ("trace", "get_related", "why"):
            chain.append(f"{name}({inp.get('card_id', '?')})")
        elif name in ("search", "brief"):
            q = (inp.get("query") or inp.get("topic", "?"))[:16]
            chain.append(f"{name}({GRAY}{q}{R})")
        else:
            chain.append(f"{BCYAN}{name}{R}")
    if len(vault_calls) > 10:
        chain.append(f"{GRAY}…+{len(vault_calls)-10}{R}")
    arrow = f" {GRAY}→{R} "
    rows.append(_row(f"{GRAY}⟶{R}  {arrow.join(chain)}"))
    rows.append(_row(f"{GRAY}Σ{R}  {BOLD}{len(vault_calls)}{R} vault calls"))

    return rows


def render_trust_score(ts) -> list[str]:
    rows = []

    def metric_row(label: str, score, detail: str) -> str:
        if score is None:
            val = f"{GRAY} N/A{R}"
            bar = f"{GRAY}░░░░░{R}"
        else:
            c = _score_color(score)
            val = f"{c}{score:.2f}{R}"
            bar = _bar(score)
        return _row(f"{BOLD}{label:<5}{R}  {val}  {bar}  {GRAY}{detail}{R}")

    knot_detail = getattr(ts, "knot_detail", "single sample — consistency unmeasurable")
    rows.append(metric_row("GRAIN", ts.grain, getattr(ts, "grain_detail", "")))
    rows.append(metric_row("GRIP",  ts.grip,  getattr(ts, "grip_detail", "")))
    rows.append(metric_row("KNOT",  ts.knot,  knot_detail))
    rows.append(metric_row("VEIN",  ts.vein,  getattr(ts, "vein_detail", "")))

    rows.append(_box_sep())

    lc = _level_color(ts.level)
    oc = _score_color(ts.overall)
    rows.append(_row(f"{BOLD}Overall{R}  {oc}{ts.overall:.2f}{R}  {lc} {ts.level} {R}"))

    return rows


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read())
    except (json.JSONDecodeError, OSError):
        return

    transcript_path = payload.get("transcript_path", "")
    if not transcript_path:
        return

    events = load_transcript(transcript_path)
    if not events:
        return

    tool_calls, response_text = extract_last_turn(events)

    vault_calls = [(base_name(n), i) for n, i in tool_calls if base_name(n) in VAULT_TOOLS]
    if not vault_calls:
        return

    sys.path.insert(0, str(ROOT / "mcp"))
    try:
        from trust import compute_trust_score, TrustScore  # noqa: E402
    except ImportError:
        return

    cited_ids_calls = [
        i.get("card_id", "").upper() for n, i in vault_calls
        if n == "get_card" and i.get("card_id")
    ]
    cited_ids_inline = re.findall(r"\[([A-Z]\d{3,4})\]", response_text)
    cited_ids = list(dict.fromkeys(cited_ids_calls + cited_ids_inline))

    card_index = load_vault_index()
    try:
        ts = compute_trust_score(response_text, cited_ids, card_index)
    except Exception:
        ts = None

    out: list[str] = [""]
    out.append(_box_top("VAULT AUDIT"))

    out.append(_row())
    out.append(_row(f"{BOLD}{WHITE}Behavior Contract{R}"))
    out.extend(render_behavior_contract(vault_calls))

    if ts is not None:
        out.append(_row())
        out.append(_row(f"{BOLD}{WHITE}Trust Score{R}"))
        out.extend(render_trust_score(ts))

    out.append(_row())
    out.append(_box_bot())

    print("\n".join(out))


if __name__ == "__main__":
    main()
