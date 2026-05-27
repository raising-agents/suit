#!/usr/bin/env python3
"""
Suit — Transcript → Vault extraction pipeline.

Usage:
    python scripts/extract.py transcript/session.txt
    python scripts/extract.py transcript/session.txt --model claude-opus-4-7

Steps:
    1. Chunk transcript into ~800-word segments
    2. Parallel LLM extraction → raw cards per chunk (with prompt caching)
    3. Dedup + merge near-identical cards
    4. Generate cross-card backlinks
    5. Write markdown to vault/
    6. Write _index.md and _open_questions.md

Customization:
    Edit DOMAIN_PRIMER below to describe your domain, subject, and key terminology.
    The primer is injected into every extraction prompt as system context.
    Well-described terminology produces far cleaner cards.
"""

import anthropic
import asyncio
import json
import re
import sys
import textwrap
import argparse
from pathlib import Path
from datetime import date

ROOT = Path(__file__).parent.parent
VAULT = ROOT / "vault"
TRANSCRIPT_DIR = ROOT / "transcript"

CARD_TYPES = ["vision", "decision", "principle", "tension", "open_question", "assumption"]

TYPE_DIRS = {
    "vision": VAULT / "vision",
    "decision": VAULT / "decisions",
    "principle": VAULT / "principles",
    "tension": VAULT / "tensions",
    "open_question": VAULT / "open_questions",
    "assumption": VAULT / "assumptions",
}

# ── DOMAIN PRIMER ────────────────────────────────────────────────────────────
# Edit this to describe your session's domain, participants, and terminology.
# Used in both extraction and merge prompts. Invest here — it pays back in
# card quality. Remove any lines that don't apply.

DOMAIN_PRIMER = textwrap.dedent("""
## Domain Context

[REQUIRED: Describe the domain, participants, and purpose of this transcript.
 Example: "This is a strategy session with the CTO of Acme Corp, discussing
 Q3 product direction and engineering priorities."]

### Participants
[List key participants and their roles, e.g.:]
- Speaker A: [Title, Company]
- Speaker B: [Title, Company]

### ASR Correction Dictionary
[Optional: If the transcript was auto-generated, list common misrecognitions.
 The extractor will interpret these correctly but keep raw text in source quotes.
 Format: "misrecognized text" → Correct Term
 Example:
 - "artis" → Acme Corp
 - "the framework" → ExactFrameworkName]

### Key Concepts — Learn These
[List domain-specific terms the model should understand precisely.
 Be explicit about acronyms, framework names, and distinguishing concepts.
 Example:
 - **XYZ Framework**: The core methodology. Components: A, B, C. The output is always...
 - **Principle vs. Decision**: Principles are guidelines (how to decide). Decisions are choices made.]

### Pre-seeded Theme Vocabulary
[List kebab-case tags that the extractor should prefer over inventing new ones.
 Theme consistency enables graph queries. List 10-20 relevant themes.
 Example:
 architecture, security, scaling, team-structure, roadmap, technical-debt,
 partnerships, hiring, compliance, product-direction]
""").strip()

# ─────────────────────────────────────────────────────────────────────────────

EXTRACT_SYSTEM = textwrap.dedent(f"""
You are extracting atomic knowledge cards from a transcript chunk.

{DOMAIN_PRIMER}

## Extraction Rules

Card types:
- vision: directional statements about where things are going (multi-year horizon)
- decision: explicit choices stated as made or being made
- principle: "we always/never do X because Y" — operating rules that guide decisions
- tension: acknowledged tradeoffs or opposing forces explicitly named
- open_question: things explicitly left open or unresolved
- assumption: unstated beliefs the strategy rests on (you may infer these)

Altitude (strategic level — assign independently of type):
- vision:    Multi-year direction. Why this exists. Where it's going.
- strategy:  How to win this year. Coherent bets and positioning choices.
- principle: Rules of engagement. How to operate regardless of context.
- tactical:  Specific near-term decisions, concrete actions, timelines.
- cross-cutting: Tensions, open questions, and assumptions that span multiple levels.

Rules:
- One claim per card. Atomic. Do not merge two distinct ideas.
- title: 4-8 words, noun-phrase naming the CONCEPT (not "we decided to..." — just the concept name)
- content: 2-4 sentences synthesizing the idea clearly.
- verbatim_quote: exact words from the transcript that anchor this card (20-60 words). Keep raw text.
- themes: 1-3 kebab-case tags from the pre-seeded vocabulary above
- confidence: high | medium | low (how clearly stated vs inferred)

Be thorough. Extract every distinct strategic concept, even if it seems tangential.

Return ONLY a JSON array of cards. No prose. No markdown fences.

Schema per card:
{{
  "type": "<vision|decision|principle|tension|open_question|assumption>",
  "altitude": "<vision|strategy|principle|tactical|cross-cutting>",
  "title": "string",
  "content": "string",
  "verbatim_quote": "string",
  "themes": ["string"],
  "confidence": "high|medium|low"
}}
""").strip()

MERGE_SYSTEM = textwrap.dedent(f"""
You are merging and deduplicating a list of knowledge cards extracted from different chunks of the same transcript.

{DOMAIN_PRIMER}

## Merge Rules
- Merge cards that express the same idea (even if worded differently). Pick the best verbatim_quote.
- Keep cards that are genuinely distinct even if related.
- Add a "related_titles" field: list of titles of other cards this one meaningfully connects to.
- Preserve all fields. Output the deduplicated, enriched array.
- Return ONLY a JSON array. No prose. No markdown fences.
""").strip()

LINK_SYSTEM = textwrap.dedent("""
You are generating cross-card backlinks for a knowledge base.

Given all cards (each with an id and title), identify meaningful relationships.
Return a JSON object mapping card_id → list of related card_ids.
Only include relationships that add insight (supports, contradicts, depends-on, instantiates).
Return ONLY the JSON object. No prose.
""").strip()


def chunk_text(text: str, max_words: int = 900) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current, count = [], [], 0
    for p in paragraphs:
        words = len(p.split())
        if count + words > max_words and current:
            chunks.append("\n\n".join(current))
            current, count = [p], words
        else:
            current.append(p)
            count += words
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    return re.sub(r"-+", "-", text)[:60]


def extract_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return json.loads(text)


async def extract_chunk(client: anthropic.AsyncAnthropic, chunk: str, chunk_idx: int, model: str) -> list[dict]:
    print(f"  Extracting chunk {chunk_idx + 1}...")
    msg = await client.messages.create(
        model=model,
        max_tokens=4096,
        system=[
            {
                "type": "text",
                "text": EXTRACT_SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": f"Transcript chunk:\n\n{chunk}",
            }
        ],
    )
    raw = msg.content[0].text
    try:
        cards = extract_json(raw)
        for card in cards:
            card["_chunk"] = chunk_idx
        return cards
    except Exception as e:
        print(f"  Warning: failed to parse chunk {chunk_idx}: {e}")
        return []


async def _merge_batch(client: anthropic.AsyncAnthropic, cards: list[dict], model: str, label: str) -> list[dict]:
    text = ""
    async with client.messages.stream(
        model=model,
        max_tokens=16000,
        system=MERGE_SYSTEM,
        messages=[{"role": "user", "content": json.dumps(cards, ensure_ascii=False)}],
    ) as stream:
        async for chunk in stream.text_stream:
            text += chunk
    try:
        return extract_json(text)
    except Exception as e:
        print(f"  Warning: merge batch {label} failed to parse: {e}")
        return cards


def _title_dedup(cards: list[dict]) -> list[dict]:
    seen, out = set(), []
    for c in cards:
        key = c.get("title", "").lower().strip()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


async def merge_cards(client: anthropic.AsyncAnthropic, all_cards: list[dict], model: str) -> list[dict]:
    print(f"  Merging and deduplicating {len(all_cards)} raw cards...")

    cards = _title_dedup(all_cards)
    print(f"  Title dedup: {len(all_cards)} → {len(cards)} cards")

    batch_size = 25

    def _batch_merge_round(cards: list[dict], round_label: str):
        batches = [cards[i:i + batch_size] for i in range(0, len(cards), batch_size)]
        print(f"  {round_label}: {len(batches)} batches of ~{batch_size}...")
        return batches

    batches1 = _batch_merge_round(cards, "Round 1")
    tasks1 = [_merge_batch(client, b, model, f"r1-{i+1}/{len(batches1)}") for i, b in enumerate(batches1)]
    r1_results = await asyncio.gather(*tasks1)
    cards = _title_dedup([c for batch in r1_results for c in batch])
    print(f"  After round 1: {len(cards)} cards")

    if len(cards) > batch_size:
        batches2 = _batch_merge_round(cards, "Round 2")
        tasks2 = [_merge_batch(client, b, model, f"r2-{i+1}/{len(batches2)}") for i, b in enumerate(batches2)]
        r2_results = await asyncio.gather(*tasks2)
        cards = _title_dedup([c for batch in r2_results for c in batch])
        print(f"  After round 2: {len(cards)} cards")

    return cards


async def generate_links(client: anthropic.AsyncAnthropic, cards: list[dict], model: str) -> dict:
    print("  Generating backlinks...")
    summary = [{"id": c["id"], "title": c["title"], "type": c["type"], "themes": c.get("themes", [])} for c in cards]
    text = ""
    async with client.messages.stream(
        model=model,
        max_tokens=8192,
        system=LINK_SYSTEM,
        messages=[{"role": "user", "content": json.dumps(summary, ensure_ascii=False)}],
    ) as stream:
        async for chunk in stream.text_stream:
            text += chunk
    try:
        return extract_json(text)
    except Exception:
        return {}


def assign_ids(cards: list[dict]) -> list[dict]:
    counters: dict[str, int] = {}
    for card in cards:
        t = card.get("type", "unknown")
        counters[t] = counters.get(t, 0) + 1
        prefix = {
            "vision": "V",
            "decision": "D",
            "principle": "P",
            "tension": "T",
            "open_question": "Q",
            "assumption": "A",
        }.get(t, "X")
        card["id"] = f"{prefix}{counters[t]:03d}"
    return cards


def write_card(card: dict, links: dict):
    card_type = card.get("type", "unknown")
    dest_dir = TYPE_DIRS.get(card_type, VAULT)
    dest_dir.mkdir(parents=True, exist_ok=True)

    card_id = card["id"]
    filename = f"{card_id}-{slugify(card['title'])}.md"
    path = dest_dir / filename

    related_ids = links.get(card_id, [])
    related_lines = "\n".join(f"- [[{rid}]]" for rid in related_ids) if related_ids else "_none_"

    themes_yaml = ", ".join(f'"{t}"' for t in card.get("themes", []))

    default_altitude = {
        "vision": "vision", "assumption": "strategy",
        "principle": "principle", "decision": "tactical",
        "tension": "cross-cutting", "open_question": "cross-cutting",
    }.get(card_type, "tactical")
    altitude = card.get("altitude", default_altitude)

    content = textwrap.dedent(f"""\
        ---
        id: {card_id}
        type: {card_type}
        altitude: {altitude}
        title: "{card['title']}"
        themes: [{themes_yaml}]
        confidence: {card.get('confidence', 'medium')}
        created: {date.today().isoformat()}
        ---

        # {card['title']}

        {card['content']}

        ## Source
        > "{card.get('verbatim_quote', '')}"

        ## Related
        {related_lines}
    """)

    path.write_text(content, encoding="utf-8")
    return path


def write_index(cards: list[dict]):
    by_type: dict[str, list[dict]] = {t: [] for t in CARD_TYPES}
    for card in cards:
        by_type.get(card.get("type", "unknown"), []).append(card)

    themes: dict[str, list[str]] = {}
    for card in cards:
        for theme in card.get("themes", []):
            themes.setdefault(theme, []).append(card["id"])

    type_labels = {
        "vision": "Vision",
        "decision": "Decisions",
        "principle": "Principles",
        "tension": "Tensions",
        "open_question": "Open Questions",
        "assumption": "Assumptions",
    }

    stats = " · ".join(
        f"{len(by_type[t])} {label.lower()}"
        for t, label in type_labels.items()
        if by_type[t]
    )

    lines = [
        "---",
        "type: index",
        f"created: {date.today().isoformat()}",
        "---",
        "",
        "# Knowledge Vault",
        "",
        f"_{stats}_",
        "",
        "## How to navigate",
        "",
        "Scan the one-liners below. Pick the card ID that matches your question.",
        "Then: `get_card(ID)` for full content · `check_alignment(decision)` to validate · `search(query)` if unsure",
        "",
        "## Card Catalog",
        "_(ID · type · themes · one-liner)_",
        "",
    ]

    for t, label in type_labels.items():
        group = by_type[t]
        if not group:
            continue
        lines.append(f"### {label}")
        lines.append("")
        for card in group:
            themes_str = ", ".join(card.get("themes", []))
            snippet = card.get("content", "").split(".")[0].strip()
            if not snippet:
                snippet = card.get("verbatim_quote", "")[:80]
            conf_marker = "★" if card.get("confidence") == "high" else ("◇" if card.get("confidence") == "low" else "·")
            lines.append(f"`{card['id']}` {conf_marker} `{themes_str}` — {snippet}")
        lines.append("")

    lines += [
        "## Theme Index",
        "",
    ]
    for theme, ids in sorted(themes.items(), key=lambda x: -len(x[1])):
        lines.append(f"- **{theme}** ({len(ids)}) → {', '.join(f'`{i}`' for i in ids)}")

    lines += [
        "",
        "## Legend",
        "★ high confidence · · medium · ◇ low",
        "Charts: `python scripts/charts.py` → charts/cosmos.png",
    ]

    (VAULT / "_index.md").write_text("\n".join(lines), encoding="utf-8")


def write_log(cards: list[dict], transcript_path: Path):
    log_path = VAULT / "_log.md"
    by_type: dict[str, int] = {}
    for c in cards:
        t = c.get("type", "unknown")
        by_type[t] = by_type.get(t, 0) + 1

    type_summary = ", ".join(f"{t}({n})" for t, n in sorted(by_type.items()))
    entry = (
        f"\n## [{date.today().isoformat()}] Ingested `{transcript_path.name}`\n"
        f"- Cards extracted: {len(cards)}\n"
        f"- Breakdown: {type_summary}\n"
    )

    if log_path.exists():
        existing = log_path.read_text(encoding="utf-8")
        log_path.write_text(existing + entry, encoding="utf-8")
    else:
        header = "---\ntype: log\n---\n\n# Vault Log\n\nAppend-only record of all ingestion runs.\n"
        log_path.write_text(header + entry, encoding="utf-8")


def write_open_questions(cards: list[dict]):
    questions = [c for c in cards if c.get("type") == "open_question"]
    lines = [
        "---",
        "type: open-questions",
        f"created: {date.today().isoformat()}",
        "---",
        "",
        "# Open Questions",
        "",
        "Things explicitly left unresolved. High-value areas for alignment.",
        "",
    ]
    for q in questions:
        lines += [
            f"## [[{q['id']}]] {q['title']}",
            "",
            q["content"],
            "",
            f"> \"{q.get('verbatim_quote', '')}\"",
            "",
        ]
    (VAULT / "_open_questions.md").write_text("\n".join(lines), encoding="utf-8")


async def run(transcript_path: Path, model: str):
    client = anthropic.AsyncAnthropic()

    print(f"Reading transcript: {transcript_path}")
    text = transcript_path.read_text(encoding="utf-8")
    chunks = chunk_text(text, max_words=900)
    print(f"Split into {len(chunks)} chunks")

    print("\nStep 1: Extracting cards from chunks (parallel)...")
    tasks = [extract_chunk(client, chunk, i, model) for i, chunk in enumerate(chunks)]
    results = await asyncio.gather(*tasks)
    raw_cards = [card for chunk_cards in results for card in chunk_cards]
    print(f"  Extracted {len(raw_cards)} raw cards")

    print("\nStep 2: Merging and deduplicating...")
    merged = await merge_cards(client, raw_cards, model)
    merged = assign_ids(merged)
    print(f"  {len(merged)} cards after merge")

    print("\nStep 3: Generating backlinks...")
    links = await generate_links(client, merged, model)

    print("\nStep 4: Writing vault...")
    for card in merged:
        write_card(card, links)

    write_index(merged)
    write_open_questions(merged)
    write_log(merged, transcript_path)

    print("\nStep 5: Generating charts...")
    try:
        import subprocess as sp
        result = sp.run(
            ["python3", str(ROOT / "scripts" / "charts.py"), "--type", "all"],
            capture_output=True, text=True, cwd=ROOT
        )
        if result.returncode == 0:
            print(result.stdout.strip())
        else:
            print(f"  Charts skipped (graphviz not installed?): {result.stderr.strip()[:120]}")
    except Exception as e:
        print(f"  Charts skipped: {e}")

    print(f"\nDone. {len(merged)} cards written to {VAULT}")
    print(f"  Index:          {VAULT / '_index.md'}")
    print(f"  Open questions: {VAULT / '_open_questions.md'}")
    print(f"  Log:            {VAULT / '_log.md'}")
    print(f"  Charts:         {ROOT / 'charts'}/")
    print(f"\nRestart Claude Code to activate the suit MCP server.")


def main():
    parser = argparse.ArgumentParser(description="Extract knowledge cards from transcript")
    parser.add_argument("transcript", type=Path, help="Path to transcript .txt file")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Claude model to use")
    args = parser.parse_args()

    if not args.transcript.exists():
        print(f"Error: {args.transcript} not found")
        sys.exit(1)

    asyncio.run(run(args.transcript, args.model))


if __name__ == "__main__":
    main()
