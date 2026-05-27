#!/usr/bin/env python3
"""
Semantic dedup of vault cards.

Strategy: group by primary theme → parallel LLM call per group → delete duplicates.
Each group is 5-20 cards. Small, fast, parallelizable. No token limit issues.

Usage:
    python scripts/dedup.py           # dry run (shows what would be deleted)
    python scripts/dedup.py --apply   # actually delete and rebuild index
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

DEDUP_SYSTEM = """
You are deduplicating strategy cards extracted from a CTO meeting transcript.

Cards in the same theme group may have been extracted from different parts of the
transcript and express the same core idea with slightly different wording.

Your job: identify duplicate groups. Two cards are duplicates if they express the
SAME strategic claim — even if phrased differently or with different verbatim quotes.

Be aggressive: if two cards make essentially the same point, they are duplicates.
Be conservative: if they express genuinely different angles, keep both.

Return a JSON array of merge groups. Each group: keep the best card (richest content,
best verbatim quote), list the rest as deletions.

Schema:
[
  {"keep": "ID_to_keep", "delete": ["ID1", "ID2"], "reason": "one line why they're dupes"}
]

If no duplicates found: return []
Return ONLY the JSON array. No prose. No markdown fences.
""".strip()


def load_vault_cards() -> list[dict]:
    cards = []
    for md in sorted(VAULT.rglob("*.md")):
        if md.name.startswith("_"):
            continue
        text = md.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---", text, re.DOTALL)
        if not m:
            continue
        fm: dict = {}
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                fm[k.strip()] = v.strip().strip('"')
        if "id" not in fm:
            continue
        tm = re.search(r"themes:\s*\[([^\]]*)\]", m.group(1))
        themes = [t.strip().strip('"') for t in tm.group(1).split(",") if t.strip()] if tm else []

        # Extract content (first paragraph after frontmatter)
        body = text[m.end():].strip()
        content_lines = [l for l in body.split("\n") if l.strip() and not l.startswith("#")]
        content_snippet = content_lines[0][:200] if content_lines else ""

        cards.append({
            "id": fm["id"],
            "title": fm.get("title", "").strip('"'),
            "type": fm.get("type", ""),
            "altitude": fm.get("altitude", ""),
            "themes": themes,
            "content": content_snippet,
            "_path": str(md),
        })
    return cards


async def dedup_group(
    client: anthropic.AsyncAnthropic,
    theme: str,
    cards: list[dict],
    model: str,
) -> list[dict]:
    """Ask LLM to find duplicates within one theme group."""
    if len(cards) < 2:
        return []

    payload = [
        {"id": c["id"], "title": c["title"], "type": c["type"], "content": c["content"]}
        for c in cards
    ]

    text = ""
    async with client.messages.stream(
        model=model,
        max_tokens=2048,
        system=DEDUP_SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Theme: {theme}\n\nCards:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
        }],
    ) as stream:
        async for chunk in stream.text_stream:
            text += chunk

    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```\w*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    try:
        result = json.loads(raw)
        return result if isinstance(result, list) else []
    except Exception as e:
        print(f"  Warning: parse error for theme '{theme}': {e}")
        return []


async def run(model: str, apply: bool):
    client = anthropic.AsyncAnthropic()

    print("Loading vault cards...")
    cards = load_vault_cards()
    print(f"  {len(cards)} cards loaded")

    # Group by primary theme
    theme_groups: dict[str, list[dict]] = defaultdict(list)
    for c in cards:
        primary = c["themes"][0] if c["themes"] else "unthemed"
        theme_groups[primary].append(c)

    print(f"  {len(theme_groups)} theme groups")
    for t, g in sorted(theme_groups.items(), key=lambda x: -len(x[1])):
        print(f"    {t}: {len(g)} cards")

    print(f"\nRunning parallel dedup across {len(theme_groups)} groups...")
    tasks = [
        dedup_group(client, theme, group, model)
        for theme, group in theme_groups.items()
    ]
    results = await asyncio.gather(*tasks)

    # Collect all merge decisions
    all_merges = []
    to_delete: set[str] = set()
    for merge_list in results:
        for m in merge_list:
            if "keep" in m and "delete" in m and m["delete"]:
                all_merges.append(m)
                for d in m["delete"]:
                    to_delete.add(d)

    print(f"\nFound {len(all_merges)} duplicate groups → {len(to_delete)} cards to delete")
    print(f"Result: {len(cards)} → {len(cards) - len(to_delete)} cards\n")

    if not all_merges:
        print("No duplicates found.")
        return

    # Show merge decisions
    path_by_id = {c["id"]: c["_path"] for c in cards}
    title_by_id = {c["id"]: c["title"] for c in cards}

    for m in sorted(all_merges, key=lambda x: x["keep"]):
        keep_id = m["keep"]
        del_ids = m["delete"]
        reason = m.get("reason", "")
        print(f"  KEEP {keep_id}: {title_by_id.get(keep_id, '?')[:60]}")
        for d in del_ids:
            print(f"  DEL  {d}: {title_by_id.get(d, '?')[:60]}")
        if reason:
            print(f"       reason: {reason}")
        print()

    if not apply:
        print("Dry run. Pass --apply to execute deletions.")
        return

    # Apply: delete duplicate files
    deleted = 0
    missing = 0
    for card_id in to_delete:
        if card_id not in path_by_id:
            missing += 1
            continue
        p = Path(path_by_id[card_id])
        if p.exists():
            p.unlink()
            deleted += 1

    print(f"Deleted {deleted} files ({missing} already missing)")

    # Rebuild index by re-running extract's write_index equivalent
    print("Rebuilding index...")
    import subprocess as sp
    result = sp.run(
        ["python3", "-c", """
from pathlib import Path
import sys
sys.path.insert(0, str(Path('scripts')))
from extract import VAULT, write_index, write_open_questions, assign_ids
import re, json

cards = []
for md in sorted(VAULT.rglob('*.md')):
    if md.name.startswith('_'): continue
    text = md.read_text()
    m = re.match(r'^---\\n(.*?)\\n---', text, re.DOTALL)
    if not m: continue
    fm = {}
    for line in m.group(1).splitlines():
        if ':' in line:
            k,v = line.split(':',1)
            fm[k.strip()] = v.strip().strip('"')
    if 'id' not in fm: continue
    tm = re.search(r'themes:\\s*\\[([^\\]]*)\\]', m.group(1))
    themes = [t.strip().strip('"') for t in tm.group(1).split(',') if t.strip()] if tm else []
    cards.append({
        'id': fm['id'], 'type': fm.get('type',''), 'title': fm.get('title','').strip('"'),
        'altitude': fm.get('altitude',''), 'themes': themes,
        'confidence': fm.get('confidence','medium'),
        'content': '', 'verbatim_quote': ''
    })

write_index(cards)
write_open_questions(cards)
print(f'Index rebuilt: {len(cards)} cards')
"""],
        capture_output=True, text=True, cwd=ROOT,
    )
    print(result.stdout.strip() or result.stderr.strip())
    print("Done. Run scripts/regen_links.py --no-llm to rebuild links.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--apply", action="store_true", help="Actually delete duplicates")
    args = parser.parse_args()
    asyncio.run(run(args.model, args.apply))


if __name__ == "__main__":
    main()
