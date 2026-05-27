#!/usr/bin/env python3
"""
Suit Vault — MCP Server

Tools:
  explore([theme])        — top-level themes or cards within a theme
  search(query)           — keyword search across all cards
  get_card(card_id)       — full card content + source quote
  check_alignment(text)   — find principles/tensions relevant to a decision
  open_questions()        — all unresolved questions from the knowledge session
"""

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import mcp.server.stdio
import mcp.types as types
from mcp.server import Server

sys.path.insert(0, str(Path(__file__).parent))
from trust import compute_trust_score, _bar as _trust_bar  # noqa: E402
from vault_graph import VAULT_GRAPH, Card, MeshScore  # noqa: E402

VAULT = Path(__file__).parent.parent / "vault"

TYPE_DIRS = {
    "vision": VAULT / "vision",
    "decision": VAULT / "decisions",
    "principle": VAULT / "principles",
    "tension": VAULT / "tensions",
    "open_question": VAULT / "open_questions",
    "assumption": VAULT / "assumptions",
}

CARD_INDEX: dict[str, Card] = {}
THEME_INDEX: dict[str, list[str]] = {}

SESSION_CALLS: list[dict] = []
SESSION_DEPTH_CLASSIFICATION: object = None

import uuid as _uuid
SESSION_ID: str = str(_uuid.uuid4())

_RESPONSE_SCHEMAS: dict[str, list[str]] = {
    "lookup": [
        "",
        "---",
        "## Response Format  [lookup]",
        "Direct answer → verbatim source quote → [XNNN] citation.",
        "Target: ≤100 words. No section headers.",
    ],
    "research": [
        "",
        "---",
        "## Response Format  [research]",
        "1. Direct answer (1-2 sentences)",
        "2. Evidence: verbatim source quote → [XNNN]",
        "3. One related tension or principle (1 sentence)",
        "Target: ≤250 words.",
    ],
    "synthesis": [
        "",
        "---",
        "## Response Format  [synthesis]",
        "### Summary   (2-3 sentences)",
        "### Evidence  (per cited card: verbatim quote → implication → [XNNN])",
        "### Tensions  (name tradeoffs from tension cards; skip if none cited)",
        "### Recommendation or Open Question",
        "Target: ≤500 words.",
    ],
}

PROTOCOL_TOOLS = {
    "auto_context", "brief", "trace", "get_related", "why",
    "get_card", "check_alignment", "open_questions", "search",
    "explore", "file_wiki", "lint", "visualize",
}

PRIMARY_TYPES = {"decision", "principle", "vision"}
_CITE_RE = re.compile(r"\[([A-Z]\d{3,4})\]")


@dataclass
class DepthClassification:
    depth: str        # "lookup" | "research" | "synthesis"
    reasoning: str
    confidence: float


@dataclass
class ContextHit:
    score: float
    card_id: str
    reasons: list


@dataclass
class CitationRecord:
    card_id: str
    exists: bool
    card_type: str
    altitude: str
    confidence: str
    retrieved: bool
    surfaced: bool


@dataclass
class BehaviorReport:
    vault_calls: list
    chain_parts: list
    user_query: str
    depth_required: str
    depth_classification: object
    traversal_needed: int

    auto_context_first: bool
    auto_context_called: bool
    first_tool: str
    check_alignment_called: bool
    get_card_calls: list
    traversal_calls: list
    get_card_set: set
    surfaced_all: set

    inline_ids: list
    records: list
    phantoms: list
    primary_unread: list
    blocked: bool
    unsurfaced: list
    unverified: list
    primary_ok: list

    required_visions: set
    altitude_anchor_missing: bool
    disconnected_pairs: list
    mesh_data: object

    trust: object
    trust_error: str

    response_text: str = ""


_ANTHROPIC_CLIENT = None


def _get_anthropic_client():
    global _ANTHROPIC_CLIENT
    if _ANTHROPIC_CLIENT is None:
        import anthropic
        _ANTHROPIC_CLIENT = anthropic.Anthropic()
    return _ANTHROPIC_CLIENT


def _classify_query_depth(query: str) -> DepthClassification:
    if not query:
        return DepthClassification(depth="lookup", reasoning="empty query", confidence=1.0)

    prompt = (
        "You are classifying a user query against a strategic knowledge vault.\n\n"
        "Classify the depth tier needed to answer this query:\n\n"
        f'Query: "{query}"\n\n'
        "Tiers:\n"
        '- "lookup": Single-fact retrieval. "What is X?" Short, bounded, no synthesis.\n'
        '- "research": Multi-card answer. Requires reading 2-5 cards, some connection.\n'
        '- "synthesis": Cross-cutting analysis. Multiple altitude levels, strategic tradeoffs.\n\n'
        "Respond with JSON only, no other text:\n"
        '{"depth": "lookup"|"research"|"synthesis", "reasoning": "<one sentence>", "confidence": 0.0-1.0}'
    )

    try:
        client = _get_anthropic_client()
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=128,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.content[0].text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw).strip()
        data = json.loads(raw)
        depth = data.get("depth", "research")
        if depth not in ("lookup", "research", "synthesis"):
            depth = "research"
        return DepthClassification(
            depth=depth,
            reasoning=data.get("reasoning", ""),
            confidence=float(data.get("confidence", 0.8)),
        )
    except Exception:
        depth = VAULT_GRAPH.question_depth(query)
        return DepthClassification(depth=depth, reasoning="heuristic fallback", confidence=0.5)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    end = text.index("---", 3)
    fm_text = text[3:end].strip()
    body = text[end + 3:].strip()
    fm: dict = {}
    for line in fm_text.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            val = val.strip().strip('"')
            if val.startswith("[") and val.endswith("]"):
                val = [v.strip().strip('"') for v in val[1:-1].split(",") if v.strip()]
            fm[key.strip()] = val
    return fm, body


def load_vault():
    CARD_INDEX.clear()
    THEME_INDEX.clear()

    for md_file in VAULT.rglob("*.md"):
        if md_file.name.startswith("_"):
            continue
        text = md_file.read_text(encoding="utf-8")
        fm, body = parse_frontmatter(text)
        if not fm.get("id"):
            continue

        card_id = fm["id"]
        themes = fm.get("themes", [])
        if isinstance(themes, str):
            themes = [themes]

        card_type = fm.get("type", "unknown")
        default_altitude = {
            "vision": "vision", "assumption": "strategy",
            "principle": "principle", "decision": "tactical",
            "tension": "cross-cutting", "open_question": "cross-cutting",
        }.get(card_type, "tactical")

        card = Card(
            id=card_id,
            type=card_type,
            altitude=fm.get("altitude", default_altitude),
            title=fm.get("title", md_file.stem),
            themes=themes,
            confidence=fm.get("confidence", "medium"),
            body=body,
            path=str(md_file),
        )

        CARD_INDEX[card_id] = card
        for theme in themes:
            THEME_INDEX.setdefault(theme, []).append(card_id)


def reload_vault():
    load_vault()
    VAULT_GRAPH.build(CARD_INDEX)


def card_summary(card: Card) -> str:
    lines = card.body.splitlines()
    content_lines = []
    in_source = False
    for line in lines:
        if line.startswith("## "):
            if "Source" in line:
                in_source = True
            else:
                in_source = False
        elif not in_source and line.strip() and not line.startswith("#"):
            content_lines.append(line)
    snippet = " ".join(content_lines)[:200].strip()
    alt_tag = f" @{card.altitude}" if card.altitude else ""
    return f"[{card.id}] **{card.title}** ({card.type}{alt_tag}, {card.confidence})\n{snippet}"


def extract_section(body: str, section: str) -> str:
    pattern = rf"##\s+{re.escape(section)}\s*\n(.*?)(?=\n##\s|\Z)"
    match = re.search(pattern, body, re.DOTALL)
    return match.group(1).strip() if match else ""


def score_card(card: Card, query_terms: list[str]) -> int:
    text = (card.title + " " + card.body + " " + " ".join(card.themes)).lower()
    return sum(text.count(term.lower()) for term in query_terms)


app = Server("suit")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="explore",
            description=(
                "Get an overview of the vault. "
                "Call with no argument for top-level themes. "
                "Call with a theme name to list cards in that theme."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "theme": {
                        "type": "string",
                        "description": "Theme name to drill into (optional). Omit for top-level overview.",
                    }
                },
            },
        ),
        types.Tool(
            name="search",
            description=(
                "Search cards by keyword or concept. "
                "Returns the most relevant cards. "
                "Use get_card to read a full card."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query — keywords or concept",
                    },
                    "type_filter": {
                        "type": "string",
                        "description": "Optional card type filter: vision|decision|principle|tension|open_question|assumption",
                    },
                },
                "required": ["query"],
            },
        ),
        types.Tool(
            name="get_card",
            description=(
                "Get full content of a card including the verbatim source quote. "
                "Use this to verify claims or read the exact words."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "card_id": {
                        "type": "string",
                        "description": "Card ID (e.g. V001, D003, P012)",
                    }
                },
                "required": ["card_id"],
            },
        ),
        types.Tool(
            name="check_alignment",
            description=(
                "Given a decision or plan you're considering, find the principles and tensions "
                "that are most relevant. Helps you validate alignment before acting."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "decision": {
                        "type": "string",
                        "description": "The decision, plan, or action you want to align-check",
                    }
                },
                "required": ["decision"],
            },
        ),
        types.Tool(
            name="open_questions",
            description=(
                "List all questions explicitly left open or unresolved. "
                "High-value areas for alignment and strategic clarification."
            ),
            inputSchema={"type": "object", "properties": {}},
        ),
        types.Tool(
            name="lint",
            description=(
                "Health check the vault. Finds cards missing source quotes, "
                "cards with no cross-links, broken wikilink references, and duplicate titles."
            ),
            inputSchema={"type": "object", "properties": {}},
        ),
        types.Tool(
            name="file_wiki",
            description=(
                "Save a synthesis, insight, or answer back into the vault as a new card. "
                "Use this when analysis produces a valuable insight that should compound. "
                "The card becomes searchable and traceable like any extracted card."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short title (4-8 words)"},
                    "content": {"type": "string", "description": "The synthesized insight (2-5 sentences)"},
                    "card_type": {
                        "type": "string",
                        "description": "Card type: vision|decision|principle|tension|open_question|assumption|synthesis",
                    },
                    "themes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1-3 theme tags (reuse existing themes where possible)",
                    },
                    "source_cards": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Card IDs this synthesis draws from",
                    },
                },
                "required": ["title", "content", "card_type", "themes"],
            },
        ),
        types.Tool(
            name="visualize",
            description=(
                "Generate a strategy chart from the vault and return the file path. "
                "Types: cosmos (full graph), tensions (tension network), themes (theme clusters), "
                "genealogy (neighborhood of one card — requires card_id)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "chart_type": {
                        "type": "string",
                        "description": "cosmos | tensions | themes | genealogy",
                    },
                    "card_id": {
                        "type": "string",
                        "description": "Required for genealogy chart (e.g. V001)",
                    },
                },
                "required": ["chart_type"],
            },
        ),
        types.Tool(
            name="get_related",
            description=(
                "Traverse the knowledge graph from a card. Returns all linked cards, grouped by type. "
                "hops=1 gives direct neighbours; hops=2 gives the full neighbourhood. "
                "Returns 200-char summaries only. Call get_card() before citing any card."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "card_id": {
                        "type": "string",
                        "description": "Card ID to start from (e.g. P003, V006)",
                    },
                    "hops": {
                        "type": "integer",
                        "description": "Graph depth: 1=direct links, 2=links-of-links. Default 1.",
                    },
                },
                "required": ["card_id"],
            },
        ),
        types.Tool(
            name="trace",
            description=(
                "Return the full altitude chain for a card: what vision it serves (UP), "
                "what decisions/principles implement it (DOWN), and what tensions/questions orbit it (CROSS). "
                "Returns 200-char summaries only. Call get_card() for any card you intend to cite."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "card_id": {
                        "type": "string",
                        "description": "Card ID to trace (e.g. D020, P003)",
                    },
                },
                "required": ["card_id"],
            },
        ),
        types.Tool(
            name="brief",
            description=(
                "ORIENTATION ONLY — surveys the decision/principle/tension landscape. "
                "Returns 200-char card summaries, NOT full cards. "
                "After brief(), you MUST call get_card() for every card you intend to cite."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The topic, question, or area to brief on",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "How many cards per section to return. Default 3.",
                    },
                },
                "required": ["topic"],
            },
        ),
        types.Tool(
            name="auto_context",
            description=(
                "CALL THIS FIRST with every user question before answering. "
                "Takes the raw user message and returns all cards that match any keyword. "
                "This is passive ambient retrieval — surfaces what's relevant without committing. "
                "Run in parallel with your own reasoning, not as a blocking step."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "The user's raw message or question",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Max cards to return. Default 10.",
                    },
                },
                "required": ["message"],
            },
        ),
        types.Tool(
            name="why",
            description=(
                "For any decision or principle, return the justification chain: "
                "what vision it serves, what assumptions it rests on, what tensions it navigates. "
                "Answers: 'What would have to be wrong for this decision to change?'"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "card_id": {
                        "type": "string",
                        "description": "Decision or principle card ID (e.g. D020, P068)",
                    },
                },
                "required": ["card_id"],
            },
        ),
        types.Tool(
            name="behavior_report",
            description=(
                "CALL THIS LAST — after all research is complete, before writing your final answer. "
                "Pass your complete draft response text as 'response'. "
                "Returns a full VAULT AUDIT transparency block: call chain, per-citation provenance, "
                "score breakdown (GRAIN/GRIP/VEIN/MESH with detail), and compliance checklist. "
                "IMPORTANT: paste the entire returned block verbatim at the END of your response."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "response": {
                        "type": "string",
                        "description": "Your complete draft response text.",
                    },
                    "retrieved_card_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Card IDs surfaced by auto_context or other summary tools this turn.",
                    },
                },
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name != "behavior_report":
        call_summary: dict = {"tool": name}
        if name == "get_card":
            call_summary["card_id"] = arguments.get("card_id", "?")
        elif name == "auto_context":
            call_summary["message"] = arguments.get("message", "")
        elif name in ("search", "brief"):
            call_summary["query"] = arguments.get("query") or arguments.get("topic", "?")
        elif name in ("trace", "get_related", "why"):
            call_summary["card_id"] = arguments.get("card_id", "?")
        SESSION_CALLS.append(call_summary)

    if name == "explore":
        theme = arguments.get("theme")
        if not theme:
            lines = ["## Vault — Themes\n"]
            type_counts: dict[str, int] = {}
            for card in CARD_INDEX.values():
                t = card.type
                type_counts[t] = type_counts.get(t, 0) + 1

            lines.append("**Card types:**")
            for t, count in sorted(type_counts.items()):
                lines.append(f"- {t}: {count} cards")
            lines.append("")
            lines.append("**Themes:**")
            for t, ids in sorted(THEME_INDEX.items(), key=lambda x: -len(x[1])):
                lines.append(f"- `{t}` ({len(ids)} cards)")
            lines.append("\nCall `explore(theme=<name>)` to drill in. Call `open_questions()` to see unresolved items.")
            return [types.TextContent(type="text", text="\n".join(lines))]

        ids = THEME_INDEX.get(theme, [])
        if not ids:
            close = [t for t in THEME_INDEX if theme.lower() in t.lower()]
            msg = f"No cards found for theme `{theme}`."
            if close:
                msg += f" Did you mean: {', '.join(close)}?"
            return [types.TextContent(type="text", text=msg)]

        lines = [f"## Theme: {theme} ({len(ids)} cards)\n"]
        for card_id in ids:
            card = CARD_INDEX[card_id]
            lines.append(card_summary(card))
            lines.append("")
        lines.append("\nUse `get_card(card_id)` to read full content + source quote.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "search":
        query = arguments["query"]
        type_filter = arguments.get("type_filter")
        terms = query.lower().split()
        candidates = [
            c for c in CARD_INDEX.values()
            if not type_filter or c.type == type_filter
        ]
        scored = [(score_card(c, terms), c) for c in candidates]
        scored = [(s, c) for s, c in scored if s > 0]
        scored.sort(key=lambda x: -x[0])
        top = scored[:8]

        if not top:
            return [types.TextContent(type="text", text=f"No results for `{query}`. Try broader terms or `explore()` to browse themes.")]

        lines = [f"## Search: `{query}` — {len(top)} results\n"]
        for _, card in top:
            lines.append(card_summary(card))
            lines.append("")
        lines.append("Use `get_card(card_id)` for full content.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "get_card":
        card_id = arguments["card_id"].upper()
        card = CARD_INDEX.get(card_id)
        if not card:
            return [types.TextContent(type="text", text=f"Card `{card_id}` not found. Use `explore()` or `search()` to find card IDs.")]

        source = extract_section(card.body, "Source")
        related = extract_section(card.body, "Related")
        content_lines = []
        for line in card.body.splitlines():
            if line.startswith("## Source") or line.startswith("## Related"):
                break
            if line.startswith("# "):
                continue
            content_lines.append(line)
        content = "\n".join(content_lines).strip()

        lines = [
            f"## [{card_id}] {card.title}",
            f"**Type:** {card.type} | **Confidence:** {card.confidence} | **Themes:** {', '.join(card.themes)}",
            "",
            content,
            "",
            "### Source (verbatim)",
            source or "_no source quote_",
            "",
            "### Related",
            related or "_none_",
            "",
            f"---\n✓ **[{card_id}]** is now cite-eligible this session.",
        ]
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "check_alignment":
        decision = arguments["decision"]
        terms = decision.lower().split()

        CONF_WEIGHT = {"high": 3, "medium": 2, "low": 1}

        def top_n(cards, n=4):
            scored = [
                (score_card(c, terms) * CONF_WEIGHT.get(c.confidence, 2), c)
                for c in cards
            ]
            scored.sort(key=lambda x: -x[0])
            return [c for _, c in scored[:n] if _ > 0] or cards[:n]

        principles = [c for c in CARD_INDEX.values() if c.type == "principle"]
        tensions = [c for c in CARD_INDEX.values() if c.type == "tension"]
        vision = [c for c in CARD_INDEX.values() if c.type == "vision"]

        header = f"`{decision[:80]}{'...' if len(decision) > 80 else ''}`"
        lines = [f"## Alignment Check: {header}\n", "### Relevant Vision"]
        for c in top_n(vision, 3):
            lines.append(card_summary(c))
            lines.append("")

        lines.append("### Relevant Principles")
        for c in top_n(principles):
            lines.append(card_summary(c))
            lines.append("")

        lines.append("### Watch: Tensions")
        for c in top_n(tensions):
            lines.append(card_summary(c))
            lines.append("")

        lines.append("Use `get_card(id)` to read source quotes. `open_questions()` to check if this area is unresolved.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "open_questions":
        questions = [c for c in CARD_INDEX.values() if c.type == "open_question"]
        if not questions:
            return [types.TextContent(type="text", text="No open questions found. Run extraction first.")]

        lines = [f"## Open Questions ({len(questions)})\n",
                 "Things explicitly left unresolved.\n"]
        for q in questions:
            lines.append(card_summary(q))
            lines.append("")
        lines.append("Use `get_card(id)` to see the exact quote.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "lint":
        issues: list[str] = []
        all_ids = set(CARD_INDEX.keys())

        for cid, card in CARD_INDEX.items():
            source = extract_section(card.body, "Source")
            related = extract_section(card.body, "Related")

            if not source or source == "_no source quote_":
                issues.append(f"⚠ {cid} `{card.title}` — missing verbatim source quote")
            if not card.themes:
                issues.append(f"⚠ {cid} `{card.title}` — no themes")

            linked_ids = re.findall(r"\[\[([A-Z]\d+)\]\]", related)
            if not linked_ids:
                issues.append(f"◌ {cid} `{card.title}` — no cross-links (orphan)")
            for lid in linked_ids:
                if lid not in all_ids:
                    issues.append(f"✗ {cid} — broken link to `{lid}` (card not found)")

        titles = [c.title.lower() for c in CARD_INDEX.values()]
        seen_titles: set[str] = set()
        for t in titles:
            if t in seen_titles:
                issues.append(f"⚠ Duplicate title detected: `{t}`")
            seen_titles.add(t)

        if not issues:
            return [types.TextContent(type="text", text=f"✓ Vault clean. {len(CARD_INDEX)} cards, no issues found.")]

        lines = [f"## Vault Lint — {len(issues)} issues\n"]
        lines += issues
        lines += ["", f"Total cards: {len(CARD_INDEX)}"]
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "file_wiki":
        import re as _re
        from datetime import date as _date
        from pathlib import Path as _Path

        title = arguments["title"]
        content = arguments["content"]
        card_type = arguments.get("card_type", "synthesis")
        themes = arguments.get("themes", [])
        source_cards = arguments.get("source_cards", [])

        type_dir_map = {
            "vision": VAULT / "vision",
            "decision": VAULT / "decisions",
            "principle": VAULT / "principles",
            "tension": VAULT / "tensions",
            "open_question": VAULT / "open_questions",
            "assumption": VAULT / "assumptions",
            "synthesis": VAULT / "synthesis",
        }
        dest_dir = type_dir_map.get(card_type, VAULT / "synthesis")
        dest_dir.mkdir(parents=True, exist_ok=True)

        prefix_map = {
            "vision": "V", "decision": "D", "principle": "P",
            "tension": "T", "open_question": "Q", "assumption": "A", "synthesis": "S",
        }
        prefix = prefix_map.get(card_type, "S")
        existing = [f for f in dest_dir.glob(f"{prefix}*.md")]
        next_num = len(existing) + 1
        card_id = f"{prefix}{next_num:03d}"

        slug = _re.sub(r"[^\w\s-]", "", title.lower())
        slug = _re.sub(r"[\s_]+", "-", slug)[:50]
        filename = f"{card_id}-{slug}.md"

        themes_yaml = ", ".join(f'"{t}"' for t in themes)
        related_lines = "\n".join(f"- [[{sid}]]" for sid in source_cards) if source_cards else "_none_"

        card_md = (
            f"---\n"
            f"id: {card_id}\n"
            f"type: {card_type}\n"
            f'title: "{title}"\n'
            f"themes: [{themes_yaml}]\n"
            f"confidence: medium\n"
            f"created: {_date.today().isoformat()}\n"
            f"origin: filed-by-claude\n"
            f"---\n\n"
            f"# {title}\n\n"
            f"{content}\n\n"
            f"## Source\n"
            f"_Synthesized by Claude from vault cards._\n\n"
            f"## Related\n"
            f"{related_lines}\n"
        )

        (dest_dir / filename).write_text(card_md, encoding="utf-8")
        reload_vault()
        return [types.TextContent(
            type="text",
            text=f"Filed as `{card_id}` → `vault/{card_type}/{filename}`\nNow searchable via `search()` and `get_card(\"{card_id}\")`."
        )]

    elif name == "visualize":
        import subprocess as _sp
        chart_type = arguments["chart_type"]
        card_id = arguments.get("card_id", "")

        root = VAULT.parent
        cmd = ["python3", str(root / "scripts" / "charts.py"), "--type", chart_type]
        if card_id:
            cmd += ["--card", card_id]

        result = _sp.run(cmd, capture_output=True, text=True, cwd=root)

        stem = f"genealogy_{card_id.upper()}" if chart_type == "genealogy" and card_id else chart_type
        png_path = root / "charts" / f"{stem}.png"
        svg_path = root / "charts" / f"{stem}.svg"

        if result.returncode != 0:
            return [types.TextContent(type="text", text=f"Chart generation failed:\n{result.stderr.strip()}")]

        lines = [f"## Chart: {chart_type}"]
        if png_path.exists():
            lines.append(f"PNG → `{png_path}` (use Read tool to view)")
        if svg_path.exists():
            lines.append(f"SVG → `{svg_path}` (open in browser for full resolution)")
        lines.append("")
        lines.append(result.stdout.strip())
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "auto_context":
        message = arguments["message"]
        max_results = int(arguments.get("max_results", 10))

        STOPWORDS = {
            "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "shall", "can", "this", "that", "these",
            "those", "i", "we", "you", "he", "she", "it", "they", "what", "how",
            "why", "when", "where", "which", "who", "and", "or", "but", "in",
            "on", "at", "to", "for", "of", "with", "by", "from", "about", "as",
            "into", "through", "during", "if", "then", "so", "not", "no",
        }
        raw_terms = re.findall(r"[a-zA-Z]{3,}", message.lower())
        terms = [t for t in raw_terms if t not in STOPWORDS]

        lexical_hits: dict[str, tuple[int, list[str]]] = {}
        if terms:
            for card in CARD_INDEX.values():
                title_lower = card.title.lower()
                themes_lower = " ".join(card.themes).lower()
                body_lower = card.body.lower()
                match_reasons: list[str] = []
                score = 0
                for term in terms:
                    if term in title_lower:
                        match_reasons.append(f"`{term}` in title")
                        score += 5
                    if term in themes_lower:
                        match_reasons.append(f"`{term}` in themes")
                        score += 3
                    body_count = body_lower.count(term)
                    if body_count > 0:
                        match_reasons.append(f"`{term}` ×{body_count} in body")
                        score += body_count
                if score > 0:
                    lexical_hits[card.id] = (score, match_reasons)

        semantic_hits: dict[str, float] = {}
        try:
            import embedder as _emb
            for cid, sim in _emb.search(message, CARD_INDEX, top_k=20):
                semantic_hits[cid] = sim
        except Exception:
            pass

        all_ids = set(lexical_hits) | set(semantic_hits)
        if not all_ids:
            term_str = ", ".join(f"`{t}`" for t in terms) if terms else f"`{message[:40]}`"
            return [types.TextContent(
                type="text",
                text=f"No vault cards matched {term_str}.\nTry `explore()` to browse themes or `brief(topic)` for a structured entry."
            )]

        max_lex = max((s for s, _ in lexical_hits.values()), default=1) or 1
        scored: list[ContextHit] = []
        for cid in all_ids:
            lex_score, lex_reasons = lexical_hits.get(cid, (0, []))
            sem_sim = semantic_hits.get(cid, 0.0)
            centrality = VAULT_GRAPH.centrality_rank.get(cid, 0.0)
            hybrid = 0.55 * sem_sim + 0.30 * (lex_score / max_lex) + 0.15 * centrality
            reasons = list(lex_reasons)
            if cid in semantic_hits and cid not in lexical_hits:
                reasons.append("semantic match")
            if centrality > 0.5 and cid not in lexical_hits and cid not in semantic_hits:
                reasons.append(f"high centrality ({centrality:.2f})")
            scored.append(ContextHit(score=hybrid, card_id=cid, reasons=reasons))

        scored.sort(key=lambda h: -h.score)
        top = scored[:max_results]

        global SESSION_DEPTH_CLASSIFICATION
        _dc = _classify_query_depth(message)
        SESSION_DEPTH_CLASSIFICATION = _dc
        _depth = _dc.depth
        _traversal_needed = {"lookup": 0, "research": 1, "synthesis": 2}[_depth]

        lines = [f"## Auto-Context: {len(top)} cards lit up for your message\n"]
        if terms:
            lines.append(f"Terms scanned: {', '.join(f'`{t}`' for t in terms)}\n")
        lines.append("Pull any thread with `trace(id)`, `get_related(id)`, or `get_card(id)`.\n")

        for hit in top:
            card = CARD_INDEX[hit.card_id]
            conf_marker = {"high": "★", "medium": "·", "low": "◇"}.get(card.confidence, "·")
            lines.append(f"**[{card.id}]** {conf_marker} **{card.title}** ({card.type})")
            lines.append(f"  → {'; '.join(dict.fromkeys(hit.reasons)) or 'semantic match'}")
            lines.append("")

        _primary_hits = [
            h.card_id for h in top
            if (_rc := CARD_INDEX.get(h.card_id)) and _rc.type in PRIMARY_TYPES
        ]
        _any_hits = [h.card_id for h in top]
        _traversal_targets = (
            _primary_hits + [c for c in _any_hits if c not in _primary_hits]
        )[:_traversal_needed]

        _router_lines = [
            "---",
            f"## Required Protocol  [{_depth} · {_traversal_needed} traversal(s)]",
        ]
        if _dc.reasoning and _dc.reasoning != "heuristic fallback":
            _router_lines.append(f"↳ {_dc.reasoning}  (confidence {_dc.confidence:.0%})")
        _router_lines.append("")
        _router_lines.append("Complete in order before `behavior_report`:")
        _router_lines.append("  [ ] `get_card(id)` for every card you intend to cite inline")
        for _i, _cid in enumerate(_traversal_targets, 1):
            _sfx = "  ← synthesis required" if _depth == "synthesis" and _i == _traversal_needed else ""
            _router_lines.append(
                f"  [ ] `trace({_cid})` or `get_related({_cid})`"
                f"   ← traversal {_i} of {_traversal_needed}{_sfx}"
            )
        _router_lines.append('  [ ] `check_alignment("your decision text")`')
        _router_lines.append('  [ ] `behavior_report(response="...", retrieved_card_ids=[...])`')
        _router_lines.extend(_RESPONSE_SCHEMAS.get(_depth, []))
        lines.append("\n".join(_router_lines))

        lines.append("---\n⚠ **Summaries only.** Cards above are not cite-eligible.\nCall `get_card(id)` for every card you intend to reference as `[XNNN]` inline.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "get_related":
        card_id = arguments["card_id"].upper()
        hops = min(int(arguments.get("hops", 1)), 2)
        card = CARD_INDEX.get(card_id)
        if not card:
            return [types.TextContent(type="text", text=f"Card `{card_id}` not found.")]

        visited: set[str] = {card_id}
        frontier: set[str] = {card_id}
        for _ in range(hops):
            next_frontier: set[str] = set()
            for cid in frontier:
                c = CARD_INDEX.get(cid)
                if not c:
                    continue
                related_text = extract_section(c.body, "Related")
                linked = re.findall(r"\[\[([A-Z]\d+)\]\]", related_text)
                for lid in linked:
                    if lid not in visited and lid in CARD_INDEX:
                        next_frontier.add(lid)
                        visited.add(lid)
            frontier = next_frontier

        neighbours = [CARD_INDEX[cid] for cid in visited if cid != card_id]
        if not neighbours:
            return [types.TextContent(type="text", text=f"No links found for `{card_id}`.")]

        by_type: dict[str, list[Card]] = {}
        for c in neighbours:
            by_type.setdefault(c.type, []).append(c)

        type_order = ["vision", "assumption", "principle", "decision", "tension", "open_question"]
        lines = [f"## Related to [{card_id}] {card.title} ({len(neighbours)} cards, {hops}-hop)\n"]
        for t in type_order:
            group = by_type.get(t, [])
            if not group:
                continue
            lines.append(f"### {t.upper()}")
            for c in sorted(group, key=lambda x: x.id):
                lines.append(card_summary(c))
                lines.append("")

        lines.append("Use `get_card(id)` for full content + source quote. Use `trace(id)` for altitude chain.")
        lines.append("---\n⚠ **Summaries only.** Cards above are not cite-eligible.\nCall `get_card(id)` for every card you intend to reference as `[XNNN]` inline.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "trace":
        card_id = arguments["card_id"].upper()
        card = CARD_INDEX.get(card_id)
        if not card:
            return [types.TextContent(type="text", text=f"Card `{card_id}` not found.")]

        related_text = extract_section(card.body, "Related")
        linked_ids = re.findall(r"\[\[([A-Z]\d+)\]\]", related_text)
        linked_cards = [CARD_INDEX[lid] for lid in linked_ids if lid in CARD_INDEX]

        from vault_graph import ALTITUDE_RANK as _ALT_RANK
        card_rank = _ALT_RANK.get(card.altitude, 3)

        up = [c for c in linked_cards if _ALT_RANK.get(c.altitude, 3) < card_rank]
        down = [c for c in linked_cards if _ALT_RANK.get(c.altitude, 3) > card_rank
                and c.type not in ("tension", "open_question")]
        cross = [c for c in linked_cards if c.type in ("tension", "open_question")]
        peer = [c for c in linked_cards if c not in up and c not in down and c not in cross]

        lines = [
            f"## Trace: [{card_id}] {card.title}",
            f"**Altitude:** {card.altitude} | **Type:** {card.type}",
            "",
            card_summary(card),
            "",
        ]

        _vision_anchors = [
            cid for cid in VAULT_GRAPH.altitude_ancestors(card_id, CARD_INDEX)
            if (vc := CARD_INDEX.get(cid)) and vc.altitude in {"vision", "strategy"}
        ]
        if _vision_anchors:
            lines.append("### REQUIRED VISION CONTEXT — get_card() these before citing")
            lines.append("These cards govern this one. Surface them to understand the strategic WHY:")
            for _vid in _vision_anchors:
                lines.append(card_summary(CARD_INDEX[_vid]))
                lines.append("")

        if up:
            lines.append("### ▲ SERVES (higher altitude — the WHY)")
            for c in sorted(up, key=lambda x: _ALT_RANK.get(x.altitude, 3)):
                lines.append(card_summary(c))
                lines.append("")

        if peer:
            lines.append("### ↔ PEERS (same altitude — sibling concepts)")
            for c in sorted(peer, key=lambda x: x.id)[:5]:
                lines.append(card_summary(c))
                lines.append("")

        if down:
            lines.append("### ▼ IMPLEMENTED BY (lower altitude — the HOW)")
            for c in sorted(down, key=lambda x: _ALT_RANK.get(x.altitude, 3), reverse=True):
                lines.append(card_summary(c))
                lines.append("")

        if cross:
            lines.append("### ⚡ TENSIONS / OPEN QUESTIONS (orbit this concept — do NOT resolve unilaterally)")
            for c in sorted(cross, key=lambda x: x.id):
                lines.append(card_summary(c))
                lines.append("")

        if not (up or down or cross or peer):
            lines.append("_No linked cards found. Card may be an orphan — run lint()._")

        lines.append("---\n⚠ **Summaries only.** Cards above are not cite-eligible.\nCall `get_card(id)` for every card you intend to reference as `[XNNN]` inline.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "brief":
        topic = arguments["topic"]
        depth = int(arguments.get("depth", 3))
        terms = topic.lower().split()

        CONF_WEIGHT = {"high": 3, "medium": 2, "low": 1}

        def top_n_by_type(type_filter, n):
            candidates = [c for c in CARD_INDEX.values() if c.type == type_filter]
            scored = [
                (score_card(c, terms) * CONF_WEIGHT.get(c.confidence, 2), c)
                for c in candidates
            ]
            scored = [(s, c) for s, c in scored if s > 0]
            scored.sort(key=lambda x: -x[0])
            return [c for _, c in scored[:n]]

        decisions = top_n_by_type("decision", depth)
        principles = top_n_by_type("principle", depth)
        tensions = top_n_by_type("tension", depth)
        questions = top_n_by_type("open_question", depth)
        visions = top_n_by_type("vision", 2)

        quotes: list[str] = []
        for c in (decisions + principles)[:4]:
            src = extract_section(c.body, "Source")
            if src and src != "_no source quote_":
                quotes.append(f"[{c.id}] {src[:200]}")

        header = f"`{topic}`"
        lines = [f"## Expert Brief: {header}\n"]

        if visions:
            lines.append("### VISION (where this points)")
            for c in visions:
                lines.append(card_summary(c))
                lines.append("")

        if decisions:
            lines.append("### DECIDED (don't re-open these)")
            for c in decisions:
                lines.append(card_summary(c))
                lines.append("")
        else:
            lines.append("### DECIDED\n_No high-relevance decisions found for this topic._\n")

        if principles:
            lines.append("### PRINCIPLES IN PLAY")
            for c in principles:
                lines.append(card_summary(c))
                lines.append("")
        else:
            lines.append("### PRINCIPLES IN PLAY\n_None found._\n")

        if tensions:
            lines.append("### TENSIONS TO RESPECT (acknowledged tradeoffs — never resolve unilaterally)")
            for c in tensions:
                lines.append(card_summary(c))
                lines.append("")
        else:
            lines.append("### TENSIONS\n_None found for this topic._\n")

        if questions:
            lines.append("### OPEN (explicitly left unresolved — don't answer as fact)")
            for c in questions:
                lines.append(card_summary(c))
                lines.append("")

        if quotes:
            lines.append("### SOURCE QUOTES (verbatim)")
            for q in quotes:
                lines.append(f"> {q}")
                lines.append("")

        _retrieve_candidates = decisions + principles + visions
        _retrieve_scored = sorted(
            _retrieve_candidates,
            key=lambda c: VAULT_GRAPH.centrality_rank.get(c.id, 0.0),
            reverse=True,
        )
        retrieve_ids = [c.id for c in _retrieve_scored[:5]]
        if retrieve_ids:
            lines.append("### RETRIEVE NEXT — orientation complete")
            lines.append("Call get_card() on these before citing them (ranked by vault centrality):")
            for cid in retrieve_ids:
                lines.append(f"  get_card(\"{cid}\")  — centrality {VAULT_GRAPH.centrality_rank.get(cid, 0.0):.2f}")
            lines.append("")

        lines.append("Orientation complete. Call get_card() for every card you intend to cite.")
        lines.append("---\n⚠ **Summaries only.** Cards above are not cite-eligible.\nCall `get_card(id)` for every card you intend to reference as `[XNNN]` inline.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "why":
        card_id = arguments["card_id"].upper()
        card = CARD_INDEX.get(card_id)
        if not card:
            return [types.TextContent(type="text", text=f"Card `{card_id}` not found.")]

        related_text = extract_section(card.body, "Related")
        linked_ids = re.findall(r"\[\[([A-Z]\d+)\]\]", related_text)
        linked_cards = [CARD_INDEX[lid] for lid in linked_ids if lid in CARD_INDEX]

        visions = [c for c in linked_cards if c.type == "vision"]
        assumptions = [c for c in linked_cards if c.type == "assumption"]
        tensions = [c for c in linked_cards if c.type == "tension"]
        questions = [c for c in linked_cards if c.type == "open_question"]

        source = extract_section(card.body, "Source")

        lines = [
            f"## Why does [{card_id}] exist?\n",
            f"**{card.title}** ({card.type}, {card.altitude})",
            "",
            "### The decision/principle itself",
            card_summary(card),
            "",
        ]

        if source:
            lines.append("### Verbatim source quote")
            lines.append(f"> {source}")
            lines.append("")

        if visions:
            lines.append("### Serves this vision (the WHY)")
            for c in visions[:3]:
                lines.append(card_summary(c))
                lines.append("")

        if assumptions:
            lines.append("### Rests on these assumptions (if wrong, this changes)")
            for c in assumptions[:3]:
                lines.append(card_summary(c))
                lines.append("")

        if tensions:
            lines.append("### Navigates these tensions (tradeoffs it acknowledges)")
            for c in tensions[:3]:
                lines.append(card_summary(c))
                lines.append("")

        if questions:
            lines.append("### Open questions in this area (unresolved)")
            for c in questions[:2]:
                lines.append(card_summary(c))
                lines.append("")

        if not (visions or assumptions):
            lines.append("_No vision/assumption cards directly linked. Check `trace()` for the altitude chain._")

        lines.append("---\n⚠ **Summaries only.** Cards above are not cite-eligible.\nCall `get_card(id)` for every card you intend to reference as `[XNNN]` inline.")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "behavior_report":
        response_text = arguments.get("response", "")
        retrieved_card_ids: list[str] = arguments.get("retrieved_card_ids") or []
        vault_calls = [c for c in SESSION_CALLS if c["tool"] in PROTOCOL_TOOLS]

        if not vault_calls:
            return [types.TextContent(
                type="text",
                text="## VAULT AUDIT [server-verified]\n⚠ No vault tool calls recorded this session.",
            )]

        inline_ids = list(dict.fromkeys(_CITE_RE.findall(response_text)))
        rpt = _build_behavior_report(vault_calls, inline_ids, response_text, retrieved_card_ids)
        _append_audit_log(rpt)
        block = _format_behavior_report(rpt)
        return [types.TextContent(
            type="text",
            text=f"PASTE THIS BLOCK VERBATIM AT THE END OF YOUR RESPONSE:\n\n{block}",
        )]

    return [types.TextContent(type="text", text=f"Unknown tool: {name}")]


def _build_behavior_report(
    vault_calls: list[dict],
    inline_ids: list[str],
    response_text: str,
    retrieved_card_ids: list[str],
) -> BehaviorReport:
    first_tool = vault_calls[0]["tool"] if vault_calls else ""
    auto_context_called = any(c["tool"] == "auto_context" for c in vault_calls)
    auto_context_first = first_tool == "auto_context"
    check_alignment_called = any(c["tool"] == "check_alignment" for c in vault_calls)
    get_card_calls = [c for c in vault_calls if c["tool"] == "get_card"]
    traversal_calls = [c for c in vault_calls if c["tool"] in ("trace", "get_related", "why")]

    ac_call = next((c for c in vault_calls if c["tool"] == "auto_context"), None)
    user_query = ac_call.get("message", "") if ac_call else ""
    _dc = (
        SESSION_DEPTH_CLASSIFICATION
        if SESSION_DEPTH_CLASSIFICATION is not None
        else _classify_query_depth(user_query)
    )
    depth_required = _dc.depth
    traversal_needed = {"lookup": 0, "research": 1, "synthesis": 2}[depth_required]

    chain_parts: list[str] = []
    for c in vault_calls:
        t = c["tool"]
        if t == "get_card":
            chain_parts.append(f"get_card({c.get('card_id', '?')})")
        elif t in ("trace", "get_related", "why"):
            chain_parts.append(f"{t}({c.get('card_id', '?')})")
        elif t in ("search", "brief"):
            chain_parts.append(f"{t}({c.get('query', '?')[:20]})")
        else:
            chain_parts.append(t)

    get_card_set = {c.get("card_id", "").upper() for c in get_card_calls if c.get("card_id")}
    surface_set = {cid.upper() for cid in retrieved_card_ids}
    surfaced_all = get_card_set | surface_set

    records = []
    for cid in inline_ids:
        _c = CARD_INDEX.get(cid)
        records.append(CitationRecord(
            card_id=cid,
            exists=_c is not None,
            card_type=_c.type if _c else "unknown",
            altitude=_c.altitude if _c else "?",
            confidence=_c.confidence if _c else "?",
            retrieved=cid in get_card_set,
            surfaced=cid in surfaced_all,
        ))

    phantoms = [r for r in records if not r.exists]
    primary_unread = [r for r in records if r.card_type in PRIMARY_TYPES and not r.retrieved]
    blocked = bool(primary_unread)
    unsurfaced = [r for r in records if r.exists and not r.surfaced and r.card_type not in PRIMARY_TYPES]
    unverified = [r for r in records if r.exists and r.surfaced and not r.retrieved and r.card_type not in PRIMARY_TYPES]
    primary_ok = [r for r in records if r.card_type in PRIMARY_TYPES and r.retrieved]

    required_visions = VAULT_GRAPH.required_vision_context(inline_ids, CARD_INDEX)
    altitude_anchor_missing = bool(required_visions) and not (required_visions & surfaced_all)
    disconnected_pairs = VAULT_GRAPH.citation_disconnected(inline_ids)
    mesh_data = VAULT_GRAPH.mesh_score(inline_ids, CARD_INDEX)

    cited_ids = [c.get("card_id", "") for c in get_card_calls if c.get("card_id")]
    trust = None
    trust_error = ""
    try:
        trust = compute_trust_score(response_text, cited_ids, CARD_INDEX)
    except Exception as exc:
        trust_error = str(exc)

    return BehaviorReport(
        vault_calls=vault_calls,
        chain_parts=chain_parts,
        user_query=user_query,
        depth_required=depth_required,
        depth_classification=_dc,
        traversal_needed=traversal_needed,
        auto_context_first=auto_context_first,
        auto_context_called=auto_context_called,
        first_tool=first_tool,
        check_alignment_called=check_alignment_called,
        get_card_calls=get_card_calls,
        traversal_calls=traversal_calls,
        get_card_set=get_card_set,
        surfaced_all=surfaced_all,
        inline_ids=inline_ids,
        records=records,
        phantoms=phantoms,
        primary_unread=primary_unread,
        blocked=blocked,
        unsurfaced=unsurfaced,
        unverified=unverified,
        primary_ok=primary_ok,
        required_visions=required_visions,
        altitude_anchor_missing=altitude_anchor_missing,
        disconnected_pairs=disconnected_pairs,
        mesh_data=mesh_data,
        trust=trust,
        trust_error=trust_error,
        response_text=response_text,
    )


def _append_audit_log(rpt: BehaviorReport) -> None:
    try:
        import time as _time

        trust = rpt.trust
        dc = rpt.depth_classification

        violations: list[str] = []
        if not rpt.auto_context_first:
            violations.append("auto_context_not_first")
        if not rpt.check_alignment_called:
            violations.append("check_alignment_missing")
        if len(rpt.traversal_calls) < rpt.traversal_needed:
            violations.append(
                f"traversal_deficit:{len(rpt.traversal_calls)}/{rpt.traversal_needed}"
            )
        if rpt.altitude_anchor_missing:
            violations.append("altitude_anchor_missing")
        for r in rpt.primary_unread:
            violations.append(f"unread:{r.card_id}:{r.card_type}")
        for r in rpt.phantoms:
            violations.append(f"phantom:{r.card_id}")

        entry = {
            "session_id":         SESSION_ID,
            "ts":                 _time.strftime("%Y-%m-%dT%H:%M:%S"),
            "query":              rpt.user_query,
            "depth":              rpt.depth_required,
            "depth_confidence":   round(dc.confidence, 2) if dc else None,
            "depth_reasoning":    dc.reasoning if dc else None,
            "vault_calls":        len(rpt.vault_calls),
            "get_card_count":     len(rpt.get_card_calls),
            "traversal_count":    len(rpt.traversal_calls),
            "traversal_needed":   rpt.traversal_needed,
            "citations":          rpt.inline_ids,
            "blocked":            rpt.blocked,
            "violations":         violations,
            "check_alignment":    rpt.check_alignment_called,
            "auto_context_first": rpt.auto_context_first,
            "trust_grain":        round(trust.grain, 3) if trust else None,
            "trust_grip":         round(trust.grip, 3) if trust else None,
            "trust_vein":         round(trust.vein, 3) if trust else None,
            "trust_overall":      round(trust.overall, 3) if trust else None,
            "trust_level":        trust.level if trust else None,
            "mesh_score":         round(rpt.mesh_data.score, 3) if rpt.mesh_data else None,
            "call_chain":         rpt.chain_parts,
            "response":           rpt.response_text[:4000] if rpt.response_text else None,
        }

        log_path = VAULT / "_log.jsonl"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    except Exception:
        pass


def _format_behavior_report(rpt: BehaviorReport) -> str:
    if rpt.blocked:
        lines = [
            "⛔ BLOCKED [cite-provenance violation]",
            "",
            "Response cannot be finalized. The following primary cards were cited",
            "without being read. Call get_card for each, verify your claims, then",
            "resubmit behavior_report:",
            "",
        ]
        for r in rpt.primary_unread:
            lines.append(f'  get_card("{r.card_id}")   ← [{r.card_id}] {r.card_type} cited but not read')
        lines += [
            "",
            "After reading all cards above:",
            '  behavior_report(response="<revised response>", retrieved_card_ids=[...])',
        ]
        return "\n".join(lines)

    SEP = "━" * 57
    trust = rpt.trust

    overall_str = f"{trust.overall:.2f}" if trust else "N/A"
    level_str = trust.level if trust else ""

    verdict = f"{level_str} {overall_str}  ·  {rpt.depth_required}  ·  {len(rpt.vault_calls)} vault calls"

    chain_lines: list[str] = []
    for i, part in enumerate(rpt.chain_parts):
        chain_lines.append(f"  {part}" if i == 0 else f"→ {part}")
    if not chain_lines:
        chain_lines = ["  (no vault calls)"]

    n_cited = len(rpt.records)
    n_retrieved = sum(1 for r in rpt.records if r.retrieved)
    n_surfaced_only = sum(1 for r in rpt.records if r.surfaced and not r.retrieved)
    n_unseen = sum(1 for r in rpt.records if not r.surfaced)

    src_parts = [f"{n_cited} cited"]
    if n_retrieved:
        src_parts.append(f"{n_retrieved} fully read")
    if n_surfaced_only:
        src_parts.append(f"{n_surfaced_only} surfaced")
    if n_unseen:
        src_parts.append(f"{n_unseen} not retrieved")
    src_header = " · ".join(src_parts)

    source_lines = [f"SOURCES  ({src_header})"]
    for r in rpt.records:
        if not r.exists:
            icon, tag = "?", "← phantom (not in vault)  ✗"
        elif r.retrieved:
            icon, tag = "★", "← get_card'd"
        elif r.surfaced:
            icon, tag = "~", "← surfaced"
        elif r.card_type in PRIMARY_TYPES:
            icon, tag = "○", "← not retrieved  ✗"
        else:
            icon, tag = "○", "← not retrieved"
        source_lines.append(
            f"  {icon} {r.card_id:<6}  {r.card_type:<13}  {r.altitude:<13}  {r.confidence:<6}  {tag}"
        )

    score_lines = ["SCORE BREAKDOWN"]
    if trust:
        mesh_val = rpt.mesh_data.score
        score_lines += [
            f"  GRAIN  {trust.grain:.2f}  {_trust_bar(trust.grain)}  {trust.grain_detail}",
            f"  GRIP   {trust.grip:.2f}  {_trust_bar(trust.grip)}  {trust.grip_detail}",
            f"  VEIN   {trust.vein:.2f}  {_trust_bar(trust.vein)}  {trust.vein_detail}",
            f"  MESH   {mesh_val:.2f}  {_trust_bar(mesh_val)}  {rpt.mesh_data.detail}",
            f"  {'─' * 53}",
            f"  OVERALL {overall_str} {level_str}"
            f"  =  GRAIN({trust.grain:.2f})×35%"
            f" + GRIP({trust.grip:.2f})×30%"
            f" + VEIN({trust.vein:.2f})×35%",
        ]
    elif rpt.trust_error:
        score_lines.append(f"  error: {rpt.trust_error}")
    else:
        score_lines.append("  (no cards retrieved — trust N/A)")

    compliance_lines = [
        f"COMPLIANCE  [{rpt.depth_required} · {rpt.traversal_needed} traversal(s) required]"
    ]
    _dc = rpt.depth_classification
    if _dc and _dc.reasoning and _dc.reasoning != "heuristic fallback":
        compliance_lines.append(f"  ↳ {_dc.reasoning}  (confidence {_dc.confidence:.0%})")
    violations: list[str] = []

    def _v(line: str) -> str:
        violations.append(line)
        return line

    if rpt.auto_context_first:
        compliance_lines.append("  ✓ auto_context called first")
    elif rpt.auto_context_called:
        compliance_lines.append(_v(f"  ✗ auto_context NOT first (first: {rpt.first_tool})"))
    else:
        compliance_lines.append(_v(f"  ✗ auto_context SKIPPED (first: {rpt.first_tool})"))

    if rpt.get_card_calls:
        ids_str = ", ".join(c.get("card_id", "?") for c in rpt.get_card_calls)
        compliance_lines.append(f"  ✓ get_card ×{len(rpt.get_card_calls)}  ({ids_str})")
    else:
        compliance_lines.append("  ~ get_card not called — claims from summaries only")

    actual_traversal = len(rpt.traversal_calls)
    if actual_traversal >= rpt.traversal_needed:
        if rpt.traversal_calls:
            tr_str = "  ".join(
                f"{c['tool']}({c.get('card_id', '?')})" for c in rpt.traversal_calls
            )
            compliance_lines.append(f"  ✓ traversal ×{actual_traversal}  {tr_str}")
        else:
            compliance_lines.append(f"  ~ no traversal (ok — {rpt.depth_required} question)")
    else:
        compliance_lines.append(
            _v(f"  ✗ traversal: {actual_traversal}/{rpt.traversal_needed} required ({rpt.depth_required})")
        )

    if rpt.check_alignment_called:
        compliance_lines.append("  ✓ check_alignment called")
    else:
        compliance_lines.append(_v("  ✗ check_alignment NOT called"))

    if rpt.required_visions:
        if not rpt.altitude_anchor_missing:
            surfaced_anchors = sorted(
                rpt.required_visions & rpt.surfaced_all,
                key=lambda x: -VAULT_GRAPH.centrality_rank.get(x, 0.0),
            )
            anchor_str = ", ".join(surfaced_anchors[:2]) if surfaced_anchors else "✓"
            compliance_lines.append(f"  ✓ vision anchor surfaced  ({anchor_str})")
        else:
            top_req = sorted(rpt.required_visions, key=lambda x: -VAULT_GRAPH.centrality_rank.get(x, 0.0))[:2]
            req_str = ", ".join(f"[{v}]" for v in top_req)
            compliance_lines.append(
                _v(f"  ✗ altitude anchor missing — governing vision not surfaced (consider: {req_str})")
            )

    n = len(rpt.records)
    n_primary = len(rpt.primary_ok)
    if n >= 2 and not rpt.phantoms and not rpt.primary_unread and not rpt.unsurfaced:
        compliance_lines.append(f"  ✓ {n} citations · {n_primary} primary · all in vault")
    else:
        if n < 2:
            compliance_lines.append(_v(f"  ✗ only {n} citation(s) — minimum 2 required"))
        for r in rpt.phantoms:
            compliance_lines.append(_v(f"  ✗ [{r.card_id}] phantom — not in vault"))
        for r in rpt.primary_unread:
            compliance_lines.append(_v(
                f"  ✗ [{r.card_id}] ({r.card_type}) cited but not get_card'd — primary sources require full retrieval"
            ))
        for r in rpt.unsurfaced:
            compliance_lines.append(_v(f"  ✗ [{r.card_id}] ({r.card_type}) cited without any retrieval"))

    for r in rpt.unverified:
        compliance_lines.append(f"  ~ [{r.card_id}] ({r.card_type}) surfaced but not get_card'd")

    if rpt.disconnected_pairs:
        pairs_str = ", ".join(f"[{a}]↔[{b}]" for a, b in rpt.disconnected_pairs[:3])
        compliance_lines.append(f"  ~ disconnected: {pairs_str} — no path in vault graph")

    out: list[str] = [
        SEP,
        "VAULT AUDIT [server-verified]",
        f"VERDICT  {verdict}",
        SEP,
        "",
        "CALL CHAIN",
    ]
    out += chain_lines
    out += ["", *source_lines, "", *score_lines, "", *compliance_lines, SEP]
    return "\n".join(out)


load_vault()
VAULT_GRAPH.build(CARD_INDEX)
try:
    import embedder as _emb_startup
    _emb_startup.load_or_build(CARD_INDEX)
except Exception:
    pass


async def main():
    async with mcp.server.stdio.stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
