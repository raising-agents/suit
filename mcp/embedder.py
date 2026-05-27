#!/usr/bin/env python3
"""
VaultEmbedder — semantic search for the CTO Strategy Vault.

Model: BAAI/bge-base-en-v1.5 (~440MB, top retrieval quality, fast on MPS)
Cache: mcp/.card_embeddings.pkl — invalidated on vault mtime change OR model change.
Verbose mode: show download/encoding progress (setup.py); silent during server startup.
Fallback: returns [] on any failure (model absent, bad cache, etc.).
"""
from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

CACHE_PATH = Path(__file__).parent / ".card_embeddings.pkl"
MODEL_NAME = "BAAI/bge-base-en-v1.5"

_embeddings: dict[str, object] = {}  # {card_id: np.ndarray}
_cache_hash: str = ""
_model = None


def _vault_hash(card_index: dict) -> str:
    """SHA1 of sorted (card_id, mtime) pairs + model name — detects vault OR model change."""
    pairs = [f"model:{MODEL_NAME}"]
    for cid, card in sorted(card_index.items()):
        p = Path(card["path"])
        mtime = p.stat().st_mtime if p.exists() else 0.0
        pairs.append(f"{cid}:{mtime:.0f}")
    return hashlib.sha1("\n".join(pairs).encode()).hexdigest()


def _embed_text(card: dict) -> str:
    return f"{card.get('title', '')}. {card.get('body', '')[:500]}"


def _get_model(verbose: bool = False):
    global _model
    if _model is None:
        if verbose:
            print(f"  Loading model {MODEL_NAME} ...", flush=True)
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
        if verbose:
            print("  ✓  Model loaded", flush=True)
    return _model


def load_or_build(card_index: dict, verbose: bool = False) -> None:
    """Load embeddings from cache or build + cache them."""
    global _embeddings, _cache_hash

    current_hash = _vault_hash(card_index)

    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, "rb") as f:
                cached = pickle.load(f)
            if cached.get("hash") == current_hash:
                _embeddings = cached["embeddings"]
                _cache_hash = current_hash
                if verbose:
                    n = len(_embeddings)
                    kb = CACHE_PATH.stat().st_size // 1024
                    print(f"  ✓  Loaded embedding cache — {n} cards ({kb}kb)", flush=True)
                return
            elif verbose:
                print("  Vault changed — rebuilding semantic index ...", flush=True)
        except Exception:
            if verbose:
                print("  Cache corrupt — rebuilding ...", flush=True)
    elif verbose:
        print("  No cache found — building semantic index ...", flush=True)

    n = len(card_index)
    if verbose:
        print(f"  Encoding {n} cards with {MODEL_NAME} ...", flush=True)
    model = _get_model(verbose=verbose)
    card_ids = list(card_index.keys())
    texts = [_embed_text(card_index[cid]) for cid in card_ids]
    vecs = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=verbose,
        convert_to_numpy=True,
    )

    _embeddings = {cid: vecs[i] for i, cid in enumerate(card_ids)}
    _cache_hash = current_hash

    try:
        with open(CACHE_PATH, "wb") as f:
            pickle.dump({"hash": current_hash, "model": MODEL_NAME, "embeddings": _embeddings}, f)
        if verbose:
            kb = CACHE_PATH.stat().st_size // 1024
            print(f"  ✓  Semantic index ready — {n} cards, cache: {kb}kb", flush=True)
    except Exception as exc:
        if verbose:
            print(f"  ⚠  Cache write failed: {exc}", file=sys.stderr, flush=True)


def search(query: str, card_index: dict, top_k: int = 10) -> list[tuple[str, float]]:
    """Return [(card_id, cosine_similarity), ...] descending. Returns [] on any failure."""
    if not _embeddings:
        return []
    try:
        import numpy as np
        model = _get_model()
        q_vec = model.encode([query], convert_to_numpy=True)[0]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0:
            return []
        q_unit = q_vec / q_norm

        scores: list[tuple[str, float]] = []
        for cid, vec in _embeddings.items():
            if cid not in card_index:
                continue
            v_norm = float(np.linalg.norm(vec))
            if v_norm == 0:
                continue
            sim = float(np.dot(q_unit, vec / v_norm))
            scores.append((cid, sim))

        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]
    except Exception:
        return []


def build_standalone(vault_path: Path, verbose: bool = True) -> int:
    """
    Load vault cards directly and build/rebuild embedding cache.
    Used by setup.py without importing the full MCP server module.
    Returns number of cards embedded (0 on failure).
    """
    card_index: dict = {}
    for md_file in vault_path.rglob("*.md"):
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
        card_index[card_id] = {
            "id": card_id,
            "title": fm.get("title", md_file.stem),
            "body": body,
            "path": str(md_file),
        }

    if not card_index:
        return 0

    load_or_build(card_index, verbose=verbose)
    return len(card_index)
