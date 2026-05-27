#!/usr/bin/env python3
"""
Strategy vault — visualization generator.

Concept graph organized by altitude (not document type):
  Vision → Strategy → Principles → Tactical
  Tensions and open questions float as cross-cutting bridges.

Charts:
  cosmos      Stratified concept graph by altitude — the primary view
  tensions    Tension network: what tensions connect across layers
  themes      Cards clustered by shared theme
  genealogy   Neighborhood of a single card (--card <ID>)

Usage:
    python scripts/charts.py                        # all charts
    python scripts/charts.py --type cosmos
    python scripts/charts.py --type genealogy --card V001

Output: charts/*.svg and charts/*.png
Requires: graphviz (dot) — brew install graphviz
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
VAULT = ROOT / "vault"
CHARTS = ROOT / "charts"

# ── Altitude palette (the primary organizing dimension) ──────────────────────
ALTITUDE_ORDER = ["vision", "strategy", "principle", "tactical", "cross-cutting"]

ALTITUDE_STYLE = {
    "vision":        {"fillcolor": "#0F3460", "fontcolor": "#FFFFFF", "layer_label": "VISION"},
    "strategy":      {"fillcolor": "#1A6B9A", "fontcolor": "#FFFFFF", "layer_label": "STRATEGY"},
    "principle":     {"fillcolor": "#1B7A4A", "fontcolor": "#FFFFFF", "layer_label": "PRINCIPLES"},
    "tactical":      {"fillcolor": "#B45309", "fontcolor": "#FFFFFF", "layer_label": "TACTICAL"},
    "cross-cutting": {"fillcolor": "#991B1B", "fontcolor": "#FFFFFF", "layer_label": "TENSIONS / OPEN"},
}

# ── Shape encodes concept category (not filing type) ─────────────────────────
TYPE_SHAPE = {
    "vision":        "box",      # positions / directions
    "decision":      "box",      # positions / directions (rounded via style)
    "assumption":    "box",      # positions / directions
    "principle":     "ellipse",  # operating rules
    "tension":       "diamond",  # conflicts
    "open_question": "pentagon", # unknowns
}


def load_vault() -> tuple[dict, dict]:
    cards: dict[str, dict] = {}
    links: dict[str, list[str]] = {}

    for md_file in VAULT.rglob("*.md"):
        if md_file.name.startswith("_"):
            continue
        text = md_file.read_text(encoding="utf-8")
        fm, body = _parse_frontmatter(text)
        if not fm.get("id"):
            continue

        card_id = fm["id"]
        themes = _parse_list_field(fm.get("themes", ""))
        card_type = fm.get("type", "decision")

        # Determine altitude — prefer explicit field, fall back by type
        altitude = fm.get("altitude") or {
            "vision": "vision", "assumption": "strategy",
            "principle": "principle", "decision": "tactical",
            "tension": "cross-cutting", "open_question": "cross-cutting",
        }.get(card_type, "tactical")

        cards[card_id] = {
            "id": card_id,
            "type": card_type,
            "altitude": altitude,
            "title": fm.get("title", md_file.stem).strip('"'),
            "themes": themes,
            "confidence": fm.get("confidence", "medium"),
        }

        related_section = _extract_section(body, "Related")
        related_ids = re.findall(r"\[\[([A-Z]\d+)\]\]", related_section)
        links[card_id] = related_ids

    return cards, links


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    try:
        end = text.index("---", 3)
        body = text[end + 3:].strip()
        fm: dict = {}
        for line in text[3:end].strip().splitlines():
            if ":" in line:
                key, _, val = line.partition(":")
                fm[key.strip()] = val.strip()
        return fm, body
    except ValueError:
        return {}, text


def _parse_list_field(val: str) -> list[str]:
    val = val.strip()
    if val.startswith("["):
        val = val[1:-1]
    return [v.strip().strip('"') for v in val.split(",") if v.strip()]


def _extract_section(body: str, section: str) -> str:
    m = re.search(rf"##\s+{re.escape(section)}\s*\n(.*?)(?=\n##\s|\Z)", body, re.DOTALL)
    return m.group(1).strip() if m else ""


def _concept_label(card: dict) -> str:
    """Short concept name — title only, no ID clutter in main graph."""
    words = card["title"].split()
    label = " ".join(words[:5]) + ("…" if len(words) > 5 else "")
    return label.replace('"', '\\"')


def _node_degree(card_id: str, links: dict) -> int:
    out_degree = len(links.get(card_id, []))
    in_degree = sum(1 for targets in links.values() if card_id in targets)
    return out_degree + in_degree


def _node_attrs(card: dict, links: dict, show_id: bool = True) -> str:
    altitude = card.get("altitude", "tactical")
    card_type = card.get("type", "decision")
    style_data = ALTITUDE_STYLE.get(altitude, ALTITUDE_STYLE["tactical"])
    shape = TYPE_SHAPE.get(card_type, "box")

    degree = _node_degree(card["id"], links)
    fontsize = max(9, min(13, 9 + degree))
    width = max(1.2, min(2.8, 0.8 + degree * 0.25))

    label_parts = [_concept_label(card)]
    if show_id:
        label_parts.append(card["id"])
    label = "\\n".join(label_parts)

    extra_style = "filled"
    if card_type in ("decision",):
        extra_style = "filled,rounded"
    if card.get("confidence") == "low":
        extra_style += ",dashed"

    tooltip = card["title"].replace('"', '\\"')

    return (
        f'label="{label}", '
        f'shape={shape}, '
        f'style="{extra_style}", '
        f'fillcolor="{style_data["fillcolor"]}", '
        f'fontcolor="{style_data["fontcolor"]}", '
        f'fontname="Helvetica Neue", '
        f'fontsize={fontsize}, '
        f'width={width:.2f}, '
        f'margin="0.25,0.12", '
        f'penwidth={"2.5" if card.get("confidence") == "high" else "1.0"}, '
        f'tooltip="{tooltip}"'
    )


def _render(dot_src: str, output_stem: str, engine: str = "dot") -> list[Path]:
    CHARTS.mkdir(exist_ok=True)
    dot_path = CHARTS / f"{output_stem}.dot"
    dot_path.write_text(dot_src, encoding="utf-8")

    outputs = []
    for fmt in ("svg", "png"):
        out = CHARTS / f"{output_stem}.{fmt}"
        res = subprocess.run(
            [engine, f"-T{fmt}", "-Gdpi=150", str(dot_path), "-o", str(out)],
            capture_output=True, text=True,
        )
        if res.returncode == 0:
            outputs.append(out)
        else:
            print(f"  {engine} error ({fmt}): {res.stderr.strip()}", file=sys.stderr)
    return outputs


# ── Chart: Cosmos (stratified altitude graph) ─────────────────────────────────

def chart_cosmos(cards: dict, links: dict) -> list[Path]:
    """
    Primary view using sfdp (Scalable Force-Directed Placement) — handles 200+ nodes fast.
    Color = altitude. Shape = concept category. Node size = connection count.
    Altitude stratification is encoded by color, not rank (sfdp is not rank-aware).
    """
    tension_ids = {c["id"] for c in cards.values() if c["type"] == "tension"}

    lines = [
        "graph cosmos {",
        '  graph [',
        '    bgcolor="white",',
        '    pad="0.8",',
        '    overlap=false,',
        '    splines=true,',
        '    K=1.2,',
        '    fontname="Helvetica Neue",',
        '  ];',
        '  edge [color="#CBD5E1", penwidth=1.0, len=2.0];',
        '',
    ]

    for card in cards.values():
        lines.append(f'  {card["id"]} [{_node_attrs(card, links)}];')

    lines.append('')

    seen: set = set()
    for src_id, targets in links.items():
        for tgt_id in targets:
            edge = tuple(sorted([src_id, tgt_id]))
            if edge in seen or tgt_id not in cards:
                continue
            seen.add(edge)
            is_tension = src_id in tension_ids or tgt_id in tension_ids
            style = ' [color="#DC2626", style=dashed, penwidth=1.8]' if is_tension else ''
            lines.append(f'  {src_id} -- {tgt_id}{style};')

    lines.append('}')

    print("  Rendering cosmos chart (sfdp)...")
    return _render("\n".join(lines), "cosmos", engine="sfdp")


# ── Chart: Tensions ───────────────────────────────────────────────────────────

def chart_tensions(cards: dict, links: dict) -> list[Path]:
    """
    Tensions as hub nodes, connected to the concepts they bridge across altitudes.
    Reveals which strategic conflicts are load-bearing.
    """
    tensions = {cid: c for cid, c in cards.items() if c["type"] == "tension"}
    open_qs = {cid: c for cid, c in cards.items() if c["type"] == "open_question"}
    if not tensions and not open_qs:
        print("  No tension/open_question cards. Skipping.")
        return []

    hubs = {**tensions, **open_qs}
    involved: set[str] = set(hubs.keys())
    for hid in hubs:
        for lid in links.get(hid, []):
            if lid in cards:
                involved.add(lid)
        for cid, clinks in links.items():
            if hid in clinks and cid in cards:
                involved.add(cid)

    lines = [
        "digraph tensions {",
        '  graph [bgcolor="white", pad="0.8", splines=curved, overlap=prism, ranksep="1.5", fontname="Helvetica Neue"];',
        '  edge [arrowsize=0.6, penwidth=1.4, style=dashed, arrowhead=none, dir=none];',
        '',
    ]

    for cid in involved:
        card = cards[cid]
        extra = ', penwidth="3.5"' if cid in hubs else ""
        lines.append(f'  {cid} [{_node_attrs(card, links)}{extra}];')

    lines.append('')
    seen: set = set()
    for hid in hubs:
        for lid in links.get(hid, []):
            if lid in involved:
                edge = tuple(sorted([hid, lid]))
                if edge not in seen:
                    seen.add(edge)
                    lines.append(f'  {hid} -> {lid} [color="#DC2626"];')
        for cid, clinks in links.items():
            if hid in clinks and cid in involved:
                edge = tuple(sorted([hid, cid]))
                if edge not in seen:
                    seen.add(edge)
                    lines.append(f'  {hid} -> {cid} [color="#DC2626"];')

    lines.append('}')
    print("  Rendering tensions chart...")
    return _render("\n".join(lines), "tensions")


# ── Chart: Themes ─────────────────────────────────────────────────────────────

def chart_themes(cards: dict, links: dict) -> list[Path]:
    """
    Cards clustered by primary theme. Cross-theme links show interdependencies.
    Color still = altitude, so you can see how altitude distributes across themes.
    """
    theme_map: dict[str, list[str]] = {}
    for cid, card in cards.items():
        primary = card["themes"][0] if card["themes"] else "unthemed"
        theme_map.setdefault(primary, []).append(cid)

    bg_colors = [
        "#EFF6FF", "#FFF7ED", "#F0FDF4", "#FEF2F2",
        "#FEFCE8", "#F5F3FF", "#F0F9FF", "#FDF4FF",
        "#ECFDF5", "#FFF1F2",
    ]

    lines = [
        "digraph themes {",
        '  graph [bgcolor="white", pad="0.6", compound=true, splines=ortho, ranksep="1.2", fontname="Helvetica Neue"];',
        '  edge [color="#CBD5E1", arrowsize=0.6, penwidth=0.8];',
        '',
    ]

    for i, (theme, cids) in enumerate(sorted(theme_map.items(), key=lambda x: -len(x[1]))):
        bg = bg_colors[i % len(bg_colors)]
        safe = re.sub(r"[^a-zA-Z0-9]", "_", theme)
        lines.append(f'  subgraph cluster_{safe} {{')
        lines.append(f'    label="{theme}"; style=rounded; bgcolor="{bg}"; fontname="Helvetica Neue Bold"; fontsize=10; pencolor="#E2E8F0";')
        for cid in cids:
            lines.append(f'    {cid} [{_node_attrs(cards[cid], links, show_id=False)}];')
        lines.append('  }')
        lines.append('')

    seen: set = set()
    for src_id, targets in links.items():
        for tgt_id in targets:
            edge = tuple(sorted([src_id, tgt_id]))
            if edge in seen or tgt_id not in cards:
                continue
            seen.add(edge)
            src_theme = (cards[src_id]["themes"] or [""])[0]
            tgt_theme = (cards[tgt_id]["themes"] or [""])[0]
            cross = src_theme != tgt_theme
            lines.append(
                f'  {src_id} -> {tgt_id}'
                + (' [color="#94A3B8", penwidth=1.5]' if cross else '') + ';'
            )

    lines.append('}')
    print("  Rendering themes chart...")
    return _render("\n".join(lines), "themes")


# ── Chart: Genealogy ──────────────────────────────────────────────────────────

def chart_genealogy(cards: dict, links: dict, center_id: str, hops: int = 2) -> list[Path]:
    """
    Concept neighborhood — show how one card connects to the wider strategy graph.
    The center card is bold; distance fades by hop count.
    """
    center_id = center_id.upper()
    if center_id not in cards:
        print(f"  Card {center_id} not found.")
        return []

    reverse: dict[str, list[str]] = {}
    for cid, targets in links.items():
        for tid in targets:
            reverse.setdefault(tid, []).append(cid)

    involved: dict[str, int] = {center_id: 0}
    frontier = {center_id}
    for hop in range(1, hops + 1):
        next_f: set[str] = set()
        for cid in frontier:
            for lid in links.get(cid, []) + reverse.get(cid, []):
                if lid in cards and lid not in involved:
                    involved[lid] = hop
                    next_f.add(lid)
        frontier = next_f

    center_card = cards[center_id]
    title_short = " ".join(center_card["title"].split()[:6])

    lines = [
        f'digraph genealogy_{center_id} {{',
        f'  label="{center_id}: {title_short}"; labelloc=t; fontsize=13; fontname="Helvetica Neue Bold"; fontcolor="#1E293B";',
        '  graph [bgcolor="white", pad="0.8", splines=curved, overlap=false, ranksep="1.4", fontname="Helvetica Neue"];',
        '  edge [color="#CBD5E1", arrowsize=0.7, penwidth=1.2, arrowhead=vee];',
        '',
    ]

    for cid, hop in involved.items():
        card = cards[cid]
        extra_pen = ', penwidth="4.0"' if cid == center_id else (', penwidth="1.5"' if hop == 1 else ', penwidth="0.8"')
        lines.append(f'  {cid} [{_node_attrs(card, links)}{extra_pen}];')

    lines.append('')
    seen: set = set()
    for src_id in involved:
        for tgt_id in links.get(src_id, []):
            if tgt_id in involved:
                edge = tuple(sorted([src_id, tgt_id]))
                if edge not in seen:
                    seen.add(edge)
                    is_tension = cards[src_id]["type"] == "tension" or cards[tgt_id]["type"] == "tension"
                    style = '[color="#DC2626", style=dashed, arrowhead=none, dir=none]' if is_tension else ''
                    lines.append(f'  {src_id} -> {tgt_id} {style};')

    lines.append('}')
    stem = f"genealogy_{center_id}"
    print(f"  Rendering genealogy for {center_id}...")
    return _render("\n".join(lines), stem)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate strategy charts from vault")
    parser.add_argument("--type", choices=["cosmos", "tensions", "themes", "genealogy", "all"],
                        default="all")
    parser.add_argument("--card", help="Card ID for genealogy (e.g. V001)")
    args = parser.parse_args()

    cards, links = load_vault()
    if not cards:
        print("Vault is empty. Run extract.py first.")
        sys.exit(1)

    total_links = sum(len(v) for v in links.values())
    print(f"Loaded {len(cards)} cards, {total_links} links")

    # Show altitude distribution
    altitudes: dict[str, int] = {}
    for c in cards.values():
        a = c.get("altitude", "tactical")
        altitudes[a] = altitudes.get(a, 0) + 1
    print("  Altitude: " + " · ".join(f"{a}={n}" for a, n in altitudes.items()))

    CHARTS.mkdir(exist_ok=True)
    generated: list[Path] = []

    if args.type in ("cosmos", "all"):
        generated += chart_cosmos(cards, links)
    if args.type in ("tensions", "all"):
        generated += chart_tensions(cards, links)
    if args.type in ("themes", "all"):
        generated += chart_themes(cards, links)
    if args.type in ("genealogy", "all") and args.card:
        generated += chart_genealogy(cards, links, args.card)
    elif args.type == "genealogy" and not args.card:
        print("Specify --card <ID> for genealogy.")

    if generated:
        print(f"\nGenerated {len(generated)} files:")
        for p in generated:
            print(f"  {p}")


if __name__ == "__main__":
    main()
