#!/usr/bin/env python3
"""
Regenerate backlinks for existing vault cards.

Strategy:
  Phase 1 (instant): Theme-overlap links — cards sharing >=1 theme are related.
  Phase 2 (LLM):     Cross-theme insight links — batched by theme group, parallel.

Usage:
    python scripts/regen_links.py              # both phases
    python scripts/regen_links.py --no-llm     # phase 1 only (instant)
"""

import anthropic
import asyncio
import json
import re
import argparse
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
VAULT = ROOT / "vault"

CROSS_LINK_SYSTEM = """
You are finding non-obvious cross-theme connections in a strategy knowledge base.

Given a list of cards from DIFFERENT themes, identify pairs that have a meaningful
relationship: supports, contradicts, depends-on, or instantiates.

Only flag genuinely insightful connections — not obvious ones (same theme cards are
already linked). Focus on surprising or load-bearing relationships across themes.

Return a JSON array of pairs: [{"from": "ID1", "to": "ID2", "reason": "one word"}]
Return ONLY the JSON array. No prose. No markdown fences.
""".strip()


def load_vault_cards() -> list[dict]:
    cards = []
    for md in VAULT.rglob("*.md"):
        if md.name.startswith("_"):
            continue
        text = md.read_text(encoding="utf-8")
        fm_match = re.match(r"^---\n(.*?)\n---", text, re.DOTALL)
        if not fm_match:
            continue
        fm: dict = {}
        for line in fm_match.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                fm[k.strip()] = v.strip().strip('"')
        if "id" not in fm:
            continue
        themes_match = re.search(r"themes:\s*\[([^\]]*)\]", fm_match.group(1))
        themes = []
        if themes_match:
            themes = [t.strip().strip('"') for t in themes_match.group(1).split(",") if t.strip()]
        cards.append({
            "id": fm["id"],
            "title": fm.get("title", "").strip('"'),
            "type": fm.get("type", ""),
            "altitude": fm.get("altitude", ""),
            "themes": themes,
            "_path": str(md),
        })
    return cards


def phase1_theme_links(cards: list[dict]) -> dict[str, set[str]]:
    """Cards sharing >=1 theme → linked. O(n²) but n=217, runs in <1ms."""
    links: dict[str, set[str]] = defaultdict(set)
    theme_to_ids: dict[str, list[str]] = defaultdict(list)
    for c in cards:
        for t in c["themes"]:
            theme_to_ids[t].append(c["id"])

    for theme, ids in theme_to_ids.items():
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                links[a].add(b)
                links[b].add(a)

    total = sum(len(v) for v in links.values()) // 2
    print(f"  Phase 1 (theme overlap): {total} links across {len(links)} cards")
    return links


async def _cross_link_batch(
    client: anthropic.AsyncAnthropic,
    sample: list[dict],
    model: str,
    label: str,
) -> list[tuple[str, str]]:
    """Ask LLM for non-obvious cross-theme links in a mixed sample."""
    payload = [{"id": c["id"], "title": c["title"], "type": c["type"], "themes": c["themes"]} for c in sample]
    text = ""
    async with client.messages.stream(
        model=model,
        max_tokens=2048,
        system=CROSS_LINK_SYSTEM,
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
    ) as stream:
        async for chunk in stream.text_stream:
            text += chunk
    try:
        raw = text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```\w*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
        pairs = json.loads(raw)
        return [(p["from"], p["to"]) for p in pairs if "from" in p and "to" in p]
    except Exception as e:
        print(f"  Warning: cross-link batch {label} parse error: {e}")
        return []


async def phase2_cross_links(
    cards: list[dict],
    existing: dict[str, set[str]],
    model: str,
) -> dict[str, set[str]]:
    """
    Sample one representative card per theme, batch into groups of 20,
    ask LLM for cross-theme insight links. Parallel calls.
    """
    client = anthropic.AsyncAnthropic()

    # One representative per theme (highest ID = most specific concept)
    theme_reps: dict[str, dict] = {}
    for c in cards:
        for t in c["themes"]:
            if t not in theme_reps:
                theme_reps[t] = c

    reps = list(theme_reps.values())
    batch_size = 20
    batches = [reps[i:i + batch_size] for i in range(0, len(reps), batch_size)]
    print(f"  Phase 2 (cross-theme LLM): {len(batches)} batches × {batch_size} reps, parallel...")

    tasks = [_cross_link_batch(client, b, model, f"{i+1}/{len(batches)}") for i, b in enumerate(batches)]
    results = await asyncio.gather(*tasks)

    extra: dict[str, set[str]] = defaultdict(set)
    added = 0
    id_set = {c["id"] for c in cards}
    for pairs in results:
        for a, b in pairs:
            if a in id_set and b in id_set and b not in existing.get(a, set()):
                extra[a].add(b)
                extra[b].add(a)
                added += 1
    print(f"  Phase 2: {added} new cross-theme links")
    return extra


def update_card_related(path: str, related_ids: list[str]):
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    related_lines = "\n".join(f"- [[{rid}]]" for rid in sorted(related_ids)) if related_ids else "_none_"
    new_text = re.sub(
        r"(## Related\n).*?(?=\n##|\Z)",
        f"\\1{related_lines}\n",
        text,
        flags=re.DOTALL,
    )
    p.write_text(new_text, encoding="utf-8")


async def run(model: str, no_llm: bool):
    print("Loading vault cards...")
    cards = load_vault_cards()
    print(f"  {len(cards)} cards loaded")

    # Phase 1: instant Python theme-overlap
    links = phase1_theme_links(cards)

    # Phase 2: LLM cross-theme (optional)
    if not no_llm:
        extra = await phase2_cross_links(cards, links, model)
        for cid, targets in extra.items():
            links[cid] = links.get(cid, set()) | targets

    total = sum(len(v) for v in links.values()) // 2
    print(f"  Total links: {total}")

    print("Writing links to vault cards...")
    path_by_id = {c["id"]: c["_path"] for c in cards}
    for cid, related in links.items():
        if cid in path_by_id and related:
            update_card_related(path_by_id[cid], list(related))
    print("  Done writing")

    print("Regenerating charts...")
    import subprocess as sp
    result = sp.run(
        ["python3", str(ROOT / "scripts" / "charts.py"), "--type", "all"],
        capture_output=True, text=True, cwd=ROOT,
    )
    if result.returncode == 0:
        print(result.stdout.strip())
    else:
        print(f"  Charts error: {result.stderr.strip()[:200]}")

    print("Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--no-llm", action="store_true", help="Phase 1 only (theme overlap)")
    args = parser.parse_args()
    asyncio.run(run(args.model, args.no_llm))


if __name__ == "__main__":
    main()
