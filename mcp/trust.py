"""
CTO Strategy Vault — Trust Scoring
Pure stdlib, zero external deps. Self-contained.

Four layers:
  GRAIN  — source provenance (card type + confidence + age decay)
  GRIP   — response confidence (lexical hedging + citation specificity)
  KNOT   — consistency (N/A for single-sample; placeholder for eval variance)
  VEIN   — attribution (response vocabulary coverage against cited cards)
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

# ── Card type → base root strength ─────────────────────────────────────────
_TYPE_STRENGTH: dict[str, float] = {
    "decision":      0.95,  # settled, authoritative
    "principle":     0.90,  # governing rules
    "vision":        0.90,  # directional — high trust
    "tension":       0.75,  # acknowledged tradeoff — valid but contested
    "assumption":    0.65,  # could be invalidated
    "synthesis":     0.70,  # claude-generated — derived, not primary
    "open_question": 0.55,  # explicitly unresolved
}

_CONF_DELTA: dict[str, float] = {"high": +0.05, "medium": 0.0, "low": -0.20}

# Vault cards don't expire like news — 365-day half-life
_HALF_LIFE_DAYS = 365.0

# Lexical hedging patterns (lower GRIP when present)
_HEDGE_RE = re.compile(
    r"\b(i think|i believe|might|may|perhaps|possibly|probably|likely|"
    r"seems|appears|unclear|uncertain|not sure|could be|somewhat|"
    r"approximately|it is possible|it seems)\b",
    re.IGNORECASE,
)

# Card ID citation pattern ([P003], [D020], etc.)
_CARD_REF_RE = re.compile(r"\[[A-Z]\d{3,4}\]")

# Stopwords for VEIN tokenisation
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "this", "that", "these",
    "those", "i", "we", "you", "he", "she", "it", "they", "and", "or",
    "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "about", "as", "into", "if", "then", "so", "not", "no", "its", "their",
    "which", "what", "when", "where", "who", "how", "all", "also", "just",
    "more", "than", "our", "his", "her", "out", "one", "use", "any",
    "each", "here", "there", "them", "they", "very", "own", "see",
}

# VEIN coverage threshold: ≥20% of sentence words must appear in cited cards
_VEIN_THRESHOLD = 0.20

# Sections to skip when scoring VEIN (metadata/contract lines)
_SKIP_HEADINGS = {
    "behavior contract", "trust score", "cards used",
    "verbatim source", "confidence", "## ",
}


@dataclass
class CardGrain:
    card_id: str
    card_type: str
    confidence: str
    content: str    # full card body
    mtime: float    # epoch — file mtime

    @property
    def root_strength(self) -> float:
        base = _TYPE_STRENGTH.get(self.card_type, 0.65)
        delta = _CONF_DELTA.get(self.confidence, 0.0)
        return max(0.0, min(1.0, base + delta))

    @property
    def freshness(self) -> float:
        age_days = max(0.0, (time.time() - self.mtime) / 86400.0)
        return math.pow(2.0, -age_days / _HALF_LIFE_DAYS)

    @property
    def is_diseased(self) -> bool:
        return self.confidence == "low" or self.root_strength < 0.30


@dataclass
class TrustScore:
    grain: float
    grip: float
    vein: float
    knot: float | None          # None = N/A (single sample)
    grain_detail: str = ""
    grip_detail: str = ""
    vein_detail: str = ""
    knot_detail: str = "single sample — consistency unmeasurable"

    @property
    def overall(self) -> float:
        # KNOT excluded from overall when N/A (single sample)
        return round(self.grain * 0.35 + self.grip * 0.30 + self.vein * 0.35, 3)

    @property
    def level(self) -> str:
        s = self.overall
        if s >= 0.80:
            return "VERIFIED"
        if s >= 0.60:
            return "HIGH"
        if s >= 0.40:
            return "MODERATE"
        if s >= 0.20:
            return "LOW"
        return "UNTRUSTED"


def _bar(score: float) -> str:
    """5-char ASCII progress bar."""
    filled = round(max(0.0, min(1.0, score)) * 5)
    return "▓" * filled + "░" * (5 - filled)


def build_grains(card_ids: list[str], card_index: dict) -> list[CardGrain]:
    """Convert cited card IDs → CardGrain objects using the loaded CARD_INDEX."""
    grains: list[CardGrain] = []
    for cid in card_ids:
        card = card_index.get(cid.upper())
        if not card:
            continue
        path = Path(card["path"])
        mtime = path.stat().st_mtime if path.exists() else time.time()
        grains.append(CardGrain(
            card_id=cid.upper(),
            card_type=card.get("type", "unknown"),
            confidence=card.get("confidence", "medium"),
            content=card.get("body", ""),
            mtime=mtime,
        ))
    return grains


def score_grain(grains: list[CardGrain]) -> tuple[float, str]:
    """GRAIN: provenance score from card type + confidence + staleness decay."""
    if not grains:
        return 0.50, "no cited cards"

    healthy = [g for g in grains if not g.is_diseased]
    health_ratio = len(healthy) / len(grains)
    avg_freshness = sum(g.freshness for g in grains) / len(grains)
    avg_root = sum(g.root_strength for g in grains) / len(grains)

    # GRAIN = 0.40*freshness + 0.35*root_strength + 0.25*health_ratio
    score = round(0.40 * avg_freshness + 0.35 * avg_root + 0.25 * health_ratio, 3)

    type_counts: dict[str, int] = {}
    for g in grains:
        type_counts[g.card_type] = type_counts.get(g.card_type, 0) + 1
    type_str = " · ".join(f"{v} {k}" for k, v in sorted(type_counts.items()))
    avg_age = sum((time.time() - g.mtime) / 86400 for g in grains) / len(grains)
    diseased_count = len(grains) - len(healthy)

    detail = f"{len(grains)} cards · avg {avg_age:.0f}d old · {type_str}"
    if diseased_count:
        detail += f" · ⚠ {diseased_count} low-confidence (diseased)"

    return score, detail


def score_grip(response: str) -> tuple[float, str]:
    """GRIP: confidence proxy from lexical hedging + card citation density."""
    if not response:
        return 0.50, "no response text"

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", response) if len(s.strip()) > 10]
    n_sentences = max(len(sentences), 1)

    hedge_matches = _HEDGE_RE.findall(response)
    hedge_count = len(hedge_matches)
    hedge_ratio = min(hedge_count / n_sentences, 1.0)

    card_refs = len(_CARD_REF_RE.findall(response))
    # Each card citation adds a small boost (up to +0.15 total)
    citation_boost = min(0.15, card_refs * 0.025)

    score = round(max(0.0, min(1.0, (1.0 - hedge_ratio * 0.55) + citation_boost)), 3)

    hedge_level = "low" if hedge_count <= 1 else "moderate" if hedge_count <= 4 else "high"
    detail = f"{hedge_level} hedging ({hedge_count} hedge words) · {card_refs} card ID citations"
    return score, detail


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {w for w in words if w not in _STOP}


def score_vein(response: str, grains: list[CardGrain]) -> tuple[float, str]:
    """VEIN: attribution — fraction of sentences whose vocabulary overlaps cited cards."""
    if not response or not grains:
        return 0.50, "no response or no cited cards"

    card_pool = _tokenize(" ".join(g.content for g in grains))
    if not card_pool:
        return 0.50, "cited cards have no content"

    # Extract scoreable sentences — skip headers and metadata sections
    sentences: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", response):
        sent = sent.strip()
        if len(sent) < 20:
            continue
        lower_sent = sent.lower()
        if any(skip in lower_sent for skip in _SKIP_HEADINGS):
            continue
        # Skip lines that are mostly card citations or markdown
        if sent.startswith("#") or sent.startswith("|") or sent.startswith("-"):
            continue
        sentences.append(sent)

    if not sentences:
        return 0.50, "no scoreable sentences found"

    grounded = 0
    for sent in sentences:
        tokens = _tokenize(sent)
        if not tokens:
            continue
        # Coverage = what fraction of sentence words appear in card vocabulary
        coverage = len(tokens & card_pool) / len(tokens)
        if coverage >= _VEIN_THRESHOLD:
            grounded += 1

    ratio = round(grounded / len(sentences), 3)
    detail = f"{grounded}/{len(sentences)} sentences covered (≥{_VEIN_THRESHOLD:.0%} vocab overlap with cited cards)"
    return ratio, detail


def compute_trust_score(
    response: str,
    cited_card_ids: list[str],
    card_index: dict,
) -> TrustScore:
    """Compute all four trust layers. KNOT is always N/A (single sample)."""
    grains = build_grains(cited_card_ids, card_index)
    grain, grain_detail = score_grain(grains)
    grip, grip_detail = score_grip(response)
    vein, vein_detail = score_vein(response, grains)

    return TrustScore(
        grain=grain,
        grip=grip,
        vein=vein,
        knot=None,
        grain_detail=grain_detail,
        grip_detail=grip_detail,
        vein_detail=vein_detail,
    )


def format_trust_report(ts: TrustScore) -> str:
    knot_val = f"{ts.knot:.2f}" if ts.knot is not None else " N/A"
    sep = "─" * 54
    inner = "\n".join([
        f"GRAIN  {ts.grain:.2f}  {_bar(ts.grain)}  {ts.grain_detail}",
        f"GRIP   {ts.grip:.2f}  {_bar(ts.grip)}  {ts.grip_detail}",
        f"KNOT  {knot_val}  {_bar(0)}  {ts.knot_detail}",
        f"VEIN   {ts.vein:.2f}  {_bar(ts.vein)}  {ts.vein_detail}",
        sep,
        f"Overall  {ts.overall:.2f}  {ts.level}",
    ])
    return f"## Trust Score [vault-grounded]\n```\n{inner}\n```"
