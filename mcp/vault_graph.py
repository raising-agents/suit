#!/usr/bin/env python3
"""
VaultGraph — network science layer for the CTO Strategy Vault.

Built once at server startup from CARD_INDEX. Uses NetworkX for:
  - PageRank + betweenness centrality (precomputed)
  - Altitude ancestor detection (required_vision_context)
  - MESH score (graph coherence of cited card sets)
  - Question depth classification (lookup / research / synthesis)
  - Citation disconnection detection

All methods are read-only and safe to call from any handler.
Rebuild via .build(CARD_INDEX) after vault mutations (reload_vault).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import networkx as nx


@dataclass
class MeshScore:
    score: float
    altitude_span: float
    connectivity: float
    vision_reach: float
    centrality_coverage: float
    detail: str


@dataclass
class Card:
    id: str
    type: str
    altitude: str
    title: str
    themes: list
    confidence: str
    body: str
    path: str

    def __getitem__(self, key: str):
        return getattr(self, key)

    def get(self, key: str, default=None):
        return getattr(self, key, default)

ALTITUDE_RANK: dict[str, int] = {
    "vision": 0,
    "strategy": 1,
    "principle": 2,
    "tactical": 3,
    "cross-cutting": 4,
}
_VISION_ALTITUDES: frozenset[str] = frozenset({"vision"})
_HIGH_ALTITUDES: frozenset[str] = frozenset({"vision", "strategy"})

_RELATED_RE = re.compile(r"\[\[([A-Z]\d+)\]\]")

_SYNTHESIS_MARKERS: frozenset[str] = frozenset({
    "why", "how", "compare", "synthesize", "recommend", "strategy",
    "tradeoff", "approach", "design", "evaluate", "assess", "plan",
    "tension", "decision", "understand", "explain", "connect",
})


def _extract_related(body: str) -> str:
    pattern = r"##\s+Related\s*\n(.*?)(?=\n##\s|\Z)"
    m = re.search(pattern, body, re.DOTALL)
    return m.group(1) if m else ""


class VaultGraph:
    """Precomputed graph metrics over the vault card network."""

    def __init__(self) -> None:
        self.G: nx.Graph = nx.Graph()
        self.pagerank: dict[str, float] = {}
        self.betweenness: dict[str, float] = {}
        self.centrality_rank: dict[str, float] = {}  # normalized 0–1 by max PageRank

    # ── Construction ─────────────────────────────────────────────────────────

    def build(self, card_index: dict) -> None:
        """(Re)build graph from CARD_INDEX. Called at startup and after file_wiki."""
        self.G.clear()

        for cid, card in card_index.items():
            self.G.add_node(
                cid,
                card_type=card.type,
                altitude=card.altitude,
                confidence=card.confidence,
                themes=card.themes,
            )

        for cid, card in card_index.items():
            related_text = _extract_related(card.body)
            for lid in _RELATED_RE.findall(related_text):
                if lid in card_index and lid != cid:
                    self.G.add_edge(cid, lid)

        if self.G.number_of_nodes() == 0:
            return

        self.pagerank = nx.pagerank(self.G, alpha=0.85)
        self.betweenness = nx.betweenness_centrality(self.G, normalized=True)

        max_pr = max(self.pagerank.values()) if self.pagerank else 1.0
        self.centrality_rank = {
            k: v / max_pr for k, v in self.pagerank.items()
        }

    # ── Centrality ────────────────────────────────────────────────────────────

    def top_central_cards(self, n: int = 10) -> list[tuple[str, float]]:
        """Top N cards by PageRank, descending."""
        return sorted(self.pagerank.items(), key=lambda x: -x[1])[:n]

    # ── Altitude ancestors ────────────────────────────────────────────────────

    def altitude_ancestors(self, card_id: str, card_index: dict) -> list[str]:
        """Direct neighbors that sit at a higher altitude than card_id."""
        card = card_index.get(card_id)
        card_rank = ALTITUDE_RANK.get(card.altitude if card else "tactical", 3)
        ancestors = []
        for neighbor in self.G.neighbors(card_id):
            n_card = card_index.get(neighbor)
            n_rank = ALTITUDE_RANK.get(n_card.altitude if n_card else "tactical", 3)
            if n_rank < card_rank:
                ancestors.append(neighbor)
        return ancestors

    def required_vision_context(
        self, cited_ids: list[str], card_index: dict, top_k: int = 3
    ) -> set[str]:
        """
        For each non-vision cited card, find its top-k vision ancestors by centrality
        (1-hop direct neighbors only — 2-hop explodes on dense graphs).
        Returns the union of top-k ancestors across all cited cards.
        At least one from this set must be surfaced; behavior_report enforces this.
        """
        required: set[str] = set()
        for cid in cited_ids:
            card = card_index.get(cid)
            if card and card.altitude in _VISION_ALTITUDES:
                continue
            if cid not in self.G:
                continue
            vision_neighbors = [
                n for n in self.G.neighbors(cid)
                if (nc := card_index.get(n)) and nc.altitude in _VISION_ALTITUDES
            ]
            # Top-k by centrality — most strategically important ancestors
            top_visions = sorted(
                vision_neighbors,
                key=lambda x: -self.centrality_rank.get(x, 0.0),
            )[:top_k]
            required.update(top_visions)
        return required

    # ── MESH score ────────────────────────────────────────────────────────────

    def mesh_score(self, cited_ids: list[str], card_index: dict) -> MeshScore:
        """
        Graph coherence of the cited card set. Four components:

        altitude_span    — how many of the 5 altitude levels are represented (0–1)
        connectivity     — fraction of cited nodes in the largest connected component (0–1)
        vision_reach     — 1.0 if any cited card is at vision altitude, else 0.0
        centrality_cov   — average normalized PageRank of cited cards (0–1)

        overall = 0.35*altitude_span + 0.25*connectivity + 0.25*vision_reach + 0.15*centrality_cov
        """
        if not cited_ids:
            return MeshScore(score=0.0, altitude_span=0.0, connectivity=0.0, vision_reach=0.0, centrality_coverage=0.0, detail="no cited cards")

        valid = [c for c in cited_ids if c in self.G]
        if not valid:
            return MeshScore(score=0.0, altitude_span=0.0, connectivity=0.0, vision_reach=0.0, centrality_coverage=0.0, detail="cited cards not in graph")

        subG = self.G.subgraph(valid)

        altitudes = set()
        for c in valid:
            _c = card_index.get(c)
            altitudes.add(ALTITUDE_RANK.get(_c.altitude if _c else "tactical", 3))
        altitude_span = len(altitudes) / len(ALTITUDE_RANK)

        if len(valid) == 1:
            connectivity = 1.0
        else:
            components = list(nx.connected_components(subG))
            largest = max(len(c) for c in components)
            connectivity = largest / len(valid)

        has_vision = any(
            (c_ := card_index.get(c)) and c_.altitude in _VISION_ALTITUDES for c in valid
        )
        vision_reach = 1.0 if has_vision else 0.0

        centrality_cov = (
            sum(self.centrality_rank.get(c, 0.0) for c in valid) / len(valid)
        )

        score = round(
            0.35 * altitude_span
            + 0.25 * connectivity
            + 0.25 * vision_reach
            + 0.15 * centrality_cov,
            3,
        )

        conn_label = "connected" if connectivity > 0.8 else f"{connectivity:.0%} connected"
        detail = (
            f"altitude span {len(altitudes)}/{len(ALTITUDE_RANK)} · "
            f"{conn_label} · "
            f"{'vision reached' if has_vision else 'no vision card'}"
        )
        return MeshScore(
            score=score,
            altitude_span=altitude_span,
            connectivity=connectivity,
            vision_reach=vision_reach,
            centrality_coverage=centrality_cov,
            detail=detail,
        )

    # ── Question depth ────────────────────────────────────────────────────────

    def question_depth(self, query: str) -> str:
        """
        Classify query complexity.
        Returns: "lookup" | "research" | "synthesis"
        """
        words = query.lower().split()
        word_count = len(words)
        marker_hits = sum(1 for w in words if w in _SYNTHESIS_MARKERS)
        if word_count > 20 or marker_hits >= 2:
            return "synthesis"
        if word_count > 8 or marker_hits >= 1:
            return "research"
        return "lookup"

    # ── Path analysis ─────────────────────────────────────────────────────────

    def shortest_path_length(self, a: str, b: str) -> int | None:
        """Shortest path hop count between two cards. None if disconnected."""
        try:
            return nx.shortest_path_length(self.G, a, b)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def citation_disconnected(
        self, cited_ids: list[str]
    ) -> list[tuple[str, str]]:
        """
        Pairs of cited cards with no path between them in the vault graph.
        Disconnected pairs = logically unrelated citations (worth flagging).
        """
        valid = [c for c in cited_ids if c in self.G]
        disconnected = []
        for i, a in enumerate(valid):
            for b in valid[i + 1 :]:
                if not nx.has_path(self.G, a, b):
                    disconnected.append((a, b))
        return disconnected


# Module-level singleton — populated by server.py at startup
VAULT_GRAPH = VaultGraph()
