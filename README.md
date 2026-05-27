# Suit

**Transcript → provenance-enforced knowledge vault with trust scoring.**

Suit extracts atomic knowledge cards from any transcript or document, builds a typed knowledge graph, and exposes it to Claude via an MCP server with built-in provenance enforcement. Every answer Claude gives from the vault is audited: every citation must trace to a card the model actually read, not a prior or a summary.

---

## What it does

1. **Extract** — `scripts/extract.py` chunks a transcript and runs parallel LLM extraction, producing typed vault cards (vision, decision, principle, tension, open_question, assumption)
2. **Graph** — `mcp/vault_graph.py` builds a NetworkX graph of card relationships, computes PageRank centrality and MESH coherence scoring
3. **Trust** — `mcp/trust.py` scores every response on four dimensions:
   - **GRAIN** — provenance: cited cards were actually read via `get_card()`
   - **GRIP** — response confidence: quoted text present, not speculation
   - **KNOT** — consistency across sessions (N/A for single samples)
   - **VEIN** — vocabulary coverage: vault terminology appears in the response
4. **Enforce** — `mcp/server.py` runs as a Claude Code MCP server; `behavior_report()` blocks responses that cite unread primary cards
5. **Audit** — `scripts/stop_hook.py` fires after every turn, prints a Vault Audit block to terminal

---

## Architecture

```
suit/
├── mcp/
│   ├── server.py          # MCP server — 14 tools (explore, search, get_card, ...)
│   ├── trust.py           # GRAIN/GRIP/KNOT/VEIN trust scoring
│   ├── vault_graph.py     # NetworkX graph, MESH score, PageRank centrality
│   ├── embedder.py        # Semantic search via sentence-transformers
│   └── requirements.txt
├── scripts/
│   ├── extract.py         # Transcript → vault pipeline (edit DOMAIN_PRIMER here)
│   ├── setup.py           # One-time MCP registration + embedding index
│   ├── stop_hook.py       # Post-turn terminal audit (Claude Code Stop hook)
│   ├── prompt_hook.py     # Pre-turn protocol reminder (UserPromptSubmit hook)
│   ├── charts.py          # Vault visualization (cosmos/tensions/themes/genealogy)
│   ├── dedup.py           # Standalone dedup utility
│   └── regen_links.py     # Regenerate backlinks without re-extracting
├── vault/
│   ├── vision/            # V001, V002 ... — multi-year direction cards
│   ├── decisions/         # D001, D002 ... — explicit choice cards
│   ├── principles/        # P001, P002 ... — operating rule cards
│   ├── tensions/          # T001, T002 ... — acknowledged tradeoff cards
│   ├── open_questions/    # Q001, Q002 ... — unresolved question cards
│   └── assumptions/       # A001, A002 ... — inferred belief cards
└── eval/
    ├── run.py             # Evaluation harness
    └── test_trust.py      # Trust score unit tests
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r mcp/requirements.txt
# Optional — enables semantic search:
pip install sentence-transformers
```

### 2. Configure your domain

Edit `scripts/extract.py`. Find `DOMAIN_PRIMER` near the top. Fill in:
- Who is speaking and in what context
- Key terminology and concepts the model should understand precisely
- ASR corrections if the transcript was auto-generated
- Pre-seeded theme vocabulary (kebab-case tags)

This is the highest-leverage configuration step. Better domain context → cleaner cards.

### 3. Extract cards from a transcript

```bash
mkdir -p transcript
cp /path/to/your/session.txt transcript/session.txt
python3 scripts/extract.py transcript/session.txt
```

Cards are written to `vault/`. An index is generated at `vault/_index.md`.

### 4. Register the MCP server

```bash
python3 scripts/setup.py
```

This registers `suit` in `~/.claude.json` for the current project directory and builds the semantic search index.

Restart Claude Code. Run `/mcp` — `suit` should appear.

### 5. Configure hooks (optional)

Add to `~/.claude/settings.json`:

```json
{
  "hooks": {
    "Stop": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "command",
            "command": "python3 /path/to/suit/scripts/stop_hook.py"
          }
        ]
      }
    ],
    "UserPromptSubmit": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "command",
            "command": "python3 /path/to/suit/scripts/prompt_hook.py"
          }
        ]
      }
    ]
  }
}
```

Also set `PROJECT_MARKER` in `scripts/prompt_hook.py` to your project directory name.

---

## MCP tools

| Tool | When to call |
|------|-------------|
| `auto_context(message)` | **First** — every turn. Ambient retrieval. |
| `explore([theme])` | Browse vault structure |
| `search(query)` | Find cards by keyword |
| `get_card(id)` | Read full card + source quote. Required before citing. |
| `brief(topic)` | Orientation — top cards per type for a topic |
| `trace(id)` | Altitude chain: what a card serves and implements |
| `get_related(id)` | Graph neighborhood |
| `why(id)` | Justification chain for a decision or principle |
| `check_alignment(text)` | Find relevant principles/tensions for a decision |
| `open_questions()` | All unresolved questions |
| `file_wiki(...)` | Save a synthesis back as a vault card |
| `visualize(type)` | Generate chart (cosmos/tensions/themes/genealogy) |
| `lint()` | Health check: missing quotes, orphans, broken links |
| `behavior_report(response, retrieved_card_ids)` | **Last** — audit the response |

### Protocol (enforced by behavior_report)

1. `auto_context(message)` — first
2. `get_card(id)` — for every card you intend to cite
3. `check_alignment(decision)` — before recommendations
4. `behavior_report(response="...", retrieved_card_ids=[...])` — last

Citing a primary card (vision/decision/principle) without `get_card` blocks the response.

---

## Trust scoring

| Dimension | Measures | Weight |
|-----------|---------|--------|
| GRAIN | Provenance: cited cards were get_card'd | 35% |
| GRIP | Response confidence: quoted text, not speculation | 30% |
| KNOT | Cross-session consistency (N/A single sample) | — |
| VEIN | Vault vocabulary coverage in response | 35% |

Levels: VERIFIED (≥0.80) · HIGH (≥0.60) · MODERATE (≥0.40) · LOW (≥0.20) · UNTRUSTED

---

## Card format

```markdown
---
id: D001
type: decision
altitude: tactical
title: "Short noun-phrase title"
themes: ["theme-one", "theme-two"]
confidence: high
created: 2026-01-01
---

# Short noun-phrase title

2-4 sentences synthesizing the claim clearly.

## Source
> "Verbatim quote from the transcript that anchors this card."

## Related
- [[V001]]
- [[P003]]
```

---

## Customization

| What to change | Where |
|----------------|-------|
| Domain context + terminology | `scripts/extract.py` → `DOMAIN_PRIMER` |
| MCP server name | `scripts/setup.py` → `MCP_NAME` and `scripts/stop_hook.py` → `MCP_NAME` |
| Vault session detection | `scripts/prompt_hook.py` → `PROJECT_MARKER` |
| Trust score weights | `mcp/trust.py` |
| Card altitude rankings | `mcp/vault_graph.py` → `ALTITUDE_RANK` |

---

## Based on

Suit is the generalized framework extracted from `raising-agents/local-agent-trust`. The trust scoring architecture (GRAIN/GRIP/KNOT/VEIN) and MESH coherence scoring originated from production use in a CTO strategy vault with 100+ cards and months of live sessions.
