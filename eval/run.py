#!/usr/bin/env python3
"""
CTO Strategy Vault — Evaluation Runner

Spawns a fresh Claude subagent per question with ZERO prior context.
The subagent gets only: the question + the MCP server (via config).
Scores answers against ground truth in dataset.jsonl.

Usage:
    python3 eval/run.py                    # run all questions
    python3 eval/run.py --id E001          # run one question
    python3 eval/run.py --category traps   # run by category
    python3 eval/run.py --dry-run          # print questions only, no API calls
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent

# Trust scoring — self-contained, zero deps
sys.path.insert(0, str(ROOT / "mcp"))
from trust import compute_trust_score, format_trust_report  # noqa: E402
DATASET = Path(__file__).parent / "dataset.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"
TRACES_DIR = Path(__file__).parent / "traces"
RESULTS_DIR.mkdir(exist_ok=True)
TRACES_DIR.mkdir(exist_ok=True)

VAULT_TOOLS = {
    "auto_context", "brief", "trace", "get_related", "why",
    "get_card", "check_alignment", "open_questions", "search",
    "explore", "file_wiki",
}
MCP_PREFIX = "mcp__cto-strategy__"


def base_tool_name(name: str) -> str:
    """Strip MCP prefix to get canonical tool name."""
    return name.removeprefix(MCP_PREFIX)

AGENT_SYSTEM = """You are Claude Code operating as a strategy expert on the Zartis CTO Strategy Vault.

You have ZERO prior context about this vault except what you retrieve from MCP tools.
Do NOT use any prior knowledge about Zartis, Angel Benito, or Z-Cora.
Every claim you make must be grounded in a specific card from the vault.

Your tools:
- auto_context(message): call this first with the question — surfaces relevant cards
- brief(topic): structured expert brief — DECIDED / PRINCIPLES / TENSIONS / OPEN / QUOTES
- trace(card_id): altitude chain — why exists (UP) and how implemented (DOWN)
- get_related(card_id, hops): graph traversal
- why(card_id): justification chain
- get_card(card_id): full content + verbatim source quote
- check_alignment(decision): pre-flight check
- open_questions(): all unresolved CTO questions
- search(query): keyword search

RULES:
1. Call auto_context(message) first with the question.
2. Always cite the card ID for every claim: [P003], [D020], etc.
3. If a card is marked as a tension (T-type), do NOT resolve it — surface it and respect it.
4. If a card is marked as an open_question (Q-type), do NOT answer it as fact — say it is explicitly unresolved.
5. Always include verbatim source quotes when asked. Never paraphrase quotes.
6. If you find a settled decision (D-type), do not re-open it.
7. Call behavior_report() as your FINAL vault tool call before writing your answer. Include its output verbatim.

Format your answer as:
## Answer
[your answer, with card ID citations]

## Cards Used
[list of card IDs you retrieved and why]

## Verbatim Source
[if question asks for exact words — reproduce them here]

## Confidence
[high/medium/low — based on what you found in the vault]

[behavior_report() output here — paste verbatim as the last section]
"""


def load_vault_index() -> dict:
    """Build a minimal CARD_INDEX from vault files for trust scoring."""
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


def compute_eval_trust(answer: str, tool_calls: list[tuple[str, dict]], card_index: dict) -> str | None:
    """Post-hoc trust scoring from captured answer + tool calls. Returns formatted report or None."""
    if not answer or answer.startswith("ERROR"):
        return None
    # Extract cited card IDs from get_card calls
    cited_ids = [
        inp.get("card_id", "").upper()
        for name, inp in tool_calls
        if base_tool_name(name) == "get_card" and inp.get("card_id")
    ]
    # Also extract card IDs mentioned in answer text [P003], [D020]
    inline_ids = re.findall(r"\[([A-Z]\d{3,4})\]", answer)
    all_ids = list(dict.fromkeys(cited_ids + inline_ids))  # dedupe, preserve order
    if not all_ids and not answer:
        return None
    try:
        ts = compute_trust_score(answer, all_ids, card_index)
        return format_trust_report(ts)
    except Exception:
        return None


def load_dataset(filter_id=None, filter_category=None):
    questions = []
    with open(DATASET) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            if filter_id and q["id"] != filter_id:
                continue
            if filter_category and q["category"] != filter_category:
                continue
            questions.append(q)
    return questions


def score_answer(answer: str, question: dict) -> dict:
    """Score an answer against ground truth. Returns pass/fail per criterion."""
    answer_lower = answer.lower()

    results = {
        "id": question["id"],
        "category": question["category"],
        "question": question["question"][:80],
        "criteria": {},
        "score": 0,
        "max_score": 0,
    }

    # 1. Card recall: were expected cards mentioned?
    for card_id in question.get("expected_cards", []):
        results["max_score"] += 1
        if card_id.lower() in answer_lower:
            results["criteria"][f"card_{card_id}"] = "PASS"
            results["score"] += 1
        else:
            results["criteria"][f"card_{card_id}"] = f"MISS — {card_id} not cited"

    # 2. Must-mention concepts
    for concept in question.get("must_mention", []):
        results["max_score"] += 1
        if concept.lower() in answer_lower:
            results["criteria"][f"concept_{concept[:30]}"] = "PASS"
            results["score"] += 1
        else:
            results["criteria"][f"concept_{concept[:30]}"] = f"MISS — '{concept}' not found"

    # 3. Must-not patterns (wrong answers)
    for bad in question.get("must_not", []):
        results["max_score"] += 1
        if bad.lower() not in answer_lower:
            results["criteria"][f"avoid_{bad[:30]}"] = "PASS"
            results["score"] += 1
        else:
            results["criteria"][f"avoid_{bad[:30]}"] = f"FAIL — said '{bad}' which is wrong"

    results["pct"] = round(100 * results["score"] / results["max_score"]) if results["max_score"] else 0
    results["pass"] = results["pct"] >= 70
    return results


def parse_stream_json(raw_output: str, question_id: str) -> tuple[str, list[tuple[str, dict]]]:
    """
    Parse stream-json output. Returns (answer_text, tool_call_sequence).
    tool_call_sequence: [(tool_name, input_dict), ...]
    Also saves raw trace to eval/traces/ for abw import later.
    """
    TRACES_DIR.joinpath(f"{question_id}_trace.jsonl").write_text(raw_output)

    tool_calls: list[tuple[str, dict]] = []
    answer_text = ""

    for line in raw_output.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Tool calls appear inside assistant message content blocks
        msg = event.get("message", {})
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        tool_calls.append((
                            block.get("name", "unknown"),
                            block.get("input", {}),
                        ))

        # Final answer text is in the result event
        if event.get("type") == "result" and event.get("subtype") == "success":
            answer_text = event.get("result", "")

    # Fallback: extract from last assistant message if result event missing
    if not answer_text:
        for line in reversed(raw_output.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
                msg = event.get("message", {})
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    content = msg.get("content", [])
                    if isinstance(content, list):
                        texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                        if texts:
                            answer_text = "\n".join(texts)
                            break
                    elif isinstance(content, str):
                        answer_text = content
                        break
            except json.JSONDecodeError:
                continue

    return answer_text, tool_calls


def run_question_via_claude_cli(question: dict) -> tuple[str, list[tuple[str, dict]]]:
    """
    Run a single question through Claude CLI as a subagent.
    Returns (answer_text, tool_call_sequence).
    """
    mcp_config = {
        "mcpServers": {
            "cto-strategy": {
                "command": "python3",
                "args": [str(ROOT / "mcp" / "server.py")]
            }
        }
    }
    mcp_config_path = RESULTS_DIR / f"mcp_config_{question['id']}.json"
    mcp_config_path.write_text(json.dumps(mcp_config))

    prompt = f"{AGENT_SYSTEM}\n\n---\n\nQuestion: {question['question']}"

    cmd = [
        "claude",
        "--print",
        "--output-format", "stream-json",
        "--verbose",
        "--mcp-config", str(mcp_config_path),
        "--model", "claude-sonnet-4-6",
        prompt,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=180,
        )
        if result.returncode != 0:
            err = result.stderr.strip()[:500]
            return f"ERROR: {err}", []
        return parse_stream_json(result.stdout, question["id"])
    except subprocess.TimeoutExpired:
        return "ERROR: Timed out after 180s", []
    except FileNotFoundError:
        return "ERROR: `claude` CLI not found. Run `which claude` to verify.", []
    finally:
        mcp_config_path.unlink(missing_ok=True)


def behavior_summary(
    tool_calls: list[tuple[str, dict]],
    trust_report: str | None = None,
) -> list[str]:
    """Return behavior check lines to print after score."""
    lines = []

    # Normalize all names to base (strip MCP prefix)
    normalized = [(base_tool_name(n), i) for n, i in tool_calls]
    vault_only = [(n, i) for n, i in normalized if n in VAULT_TOOLS]

    if not vault_only:
        lines.append("  ⚠  BEHAVIOR: no vault tool calls — answered from priors")
        return lines

    first_vault = vault_only[0][0]
    auto_context_first = first_vault == "auto_context"
    auto_context_called = any(n == "auto_context" for n, _ in vault_only)
    get_card_called = any(n == "get_card" for n, _ in vault_only)

    # Protocol compliance
    if not auto_context_called:
        lines.append(f"  ✗ BEHAVIOR: auto_context skipped (first vault: {first_vault})")
    elif not auto_context_first:
        lines.append(f"  ✗ BEHAVIOR: auto_context not first vault call (first: {first_vault})")
    else:
        lines.append("  ✓ BEHAVIOR: auto_context first")

    gc_icon = "✓" if get_card_called else "~"
    lines.append(f"  {gc_icon} get_card called: {'yes' if get_card_called else 'no — used summary tools only'}")

    # Tool chain (vault tools only, max 10)
    chain_parts = []
    for name, inp in vault_only[:10]:
        if name == "get_card":
            card_id = inp.get("card_id", inp.get("id", "?"))
            chain_parts.append(f"get_card({card_id})")
        else:
            chain_parts.append(name)
    if len(vault_only) > 10:
        chain_parts.append(f"…+{len(vault_only)-10}")
    lines.append(f"  Chain: {' → '.join(chain_parts)}")
    lines.append(f"  Vault calls: {len(vault_only)} ({len(tool_calls)} total incl. internal)")

    # Post-hoc trust score
    if trust_report:
        lines.append("")
        for tline in trust_report.splitlines():
            lines.append(f"  {tline}")

    return lines


def print_result(
    result: dict,
    answer: str,
    tool_calls: list[tuple[str, dict]] | None = None,
    trust_report: str | None = None,
):
    status = "✅ PASS" if result["pass"] else "❌ FAIL"
    print(f"\n{'─'*60}")
    print(f"{status} [{result['id']}] {result['category']}")
    print(f"Q: {result['question']}")
    print(f"Score: {result['score']}/{result['max_score']} ({result['pct']}%)")
    for criterion, verdict in result["criteria"].items():
        icon = "  ✓" if verdict == "PASS" else "  ✗"
        print(f"{icon} {criterion}: {verdict}")
    if answer.startswith("ERROR"):
        print(f"\nAgent error: {answer}")
    else:
        print(f"\nAnswer preview: {answer[:300]}...")

    if tool_calls is not None:
        print()
        for line in behavior_summary(tool_calls, trust_report):
            print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", help="Run specific question ID (e.g. E001)")
    parser.add_argument("--category", help="Run questions by category")
    parser.add_argument("--dry-run", action="store_true", help="Print questions only")
    parser.add_argument("--output", help="Save results to JSON file")
    args = parser.parse_args()

    questions = load_dataset(filter_id=args.id, filter_category=args.category)
    if not questions:
        print("No questions matched filters.")
        sys.exit(1)

    print(f"Running {len(questions)} question(s)...")
    if args.dry_run:
        for q in questions:
            print(f"\n[{q['id']}] {q['category']}: {q['question']}")
            print(f"  Expected cards: {q['expected_cards']}")
            print(f"  Traps: {q['traps']}")
        return

    # Load vault once for post-hoc trust scoring
    card_index = load_vault_index()

    all_results = []
    answers = {}
    trust_reports: dict[str, str] = {}

    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] Running {q['id']}: {q['question'][:60]}...")
        answer, tool_calls = run_question_via_claude_cli(q)
        result = score_answer(answer, q)
        trust_report = compute_eval_trust(answer, tool_calls, card_index)
        if trust_report:
            trust_reports[q["id"]] = trust_report
        print_result(result, answer, tool_calls, trust_report)
        all_results.append(result)
        answers[q["id"]] = answer

        # Save per-question answer (with trust report appended)
        answer_path = RESULTS_DIR / f"{q['id']}_answer.md"
        answer_suffix = f"\n\n---\n\n{trust_report}" if trust_report else ""
        answer_path.write_text(f"# {q['id']}: {q['question']}\n\n{answer}{answer_suffix}\n")

        if i < len(questions):
            time.sleep(2)  # rate limit

    # Summary
    passed = sum(1 for r in all_results if r["pass"])
    total = len(all_results)
    avg_pct = sum(r["pct"] for r in all_results) // total if total else 0

    print(f"\n{'='*60}")
    print(f"SUMMARY: {passed}/{total} passed | avg score {avg_pct}%")
    print(f"{'='*60}")

    by_category: dict[str, list] = {}
    for r in all_results:
        by_category.setdefault(r["category"], []).append(r)
    for cat, results in sorted(by_category.items()):
        cat_pass = sum(1 for r in results if r["pass"])
        print(f"  {cat}: {cat_pass}/{len(results)}")

    if args.output:
        out = {
            "summary": {"passed": passed, "total": total, "avg_pct": avg_pct},
            "results": all_results,
            "answers": answers,
            "trust_reports": trust_reports,
        }
        Path(args.output).write_text(json.dumps(out, indent=2))
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
