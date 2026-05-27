#!/usr/bin/env python3
"""
Suit — one-time MCP setup.

Registers the Suit MCP server in ~/.claude.json and builds the
semantic search index (downloads embedding model on first run, ~440MB).

Run:
    python3 scripts/setup.py          # register MCP + build embeddings
    python3 scripts/setup.py --check  # verify current state only
    python3 scripts/setup.py --embeddings-only  # rebuild index without touching MCP config
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

MCP_NAME = "suit"


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _claude_json_path() -> Path:
    return Path.home() / ".claude.json"


def _server_path(root: Path) -> Path:
    return root / "mcp" / "server.py"


def _vault_path(root: Path) -> Path:
    return root / "vault"


def _validate(root: Path) -> list[str]:
    errors: list[str] = []
    if not _server_path(root).exists():
        errors.append(f"server.py not found: {_server_path(root)}")
    try:
        import mcp  # noqa: F401
    except ImportError:
        errors.append(
            f"mcp package missing — run: {sys.executable} -m pip install mcp"
        )
    return errors


def _load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_config(path: Path, config: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")


def _build_mcp_entry(root: Path) -> dict:
    return {
        "type": "stdio",
        "command": sys.executable,
        "args": [str(_server_path(root))],
        "env": {},
    }


def _current_entry(config: dict, project_key: str) -> dict | None:
    return (
        config.get("projects", {})
        .get(project_key, {})
        .get("mcpServers", {})
        .get(MCP_NAME)
    )


def cmd_build_embeddings(root: Path, sep: str) -> bool:
    print()
    print("  Semantic Index")
    print()

    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
    except ImportError:
        print(f"  ⚠  sentence-transformers not installed.")
        print(f"     Run: {sys.executable} -m pip install sentence-transformers")
        print(f"     Then re-run setup.py — semantic search will be lexical-only until then.")
        return False

    mcp_dir = root / "mcp"
    sys.path.insert(0, str(mcp_dir))

    try:
        import embedder
    except ImportError as exc:
        print(f"  ✗  Could not import embedder: {exc}")
        return False

    vault = _vault_path(root)
    if not vault.exists():
        print(f"  ✗  Vault not found: {vault}")
        return False

    print(f"  Model   : {embedder.MODEL_NAME}")
    print(f"  Vault   : {vault}")
    print(f"  Cache   : {embedder.CACHE_PATH}")
    print()

    t0 = time.time()
    n = embedder.build_standalone(vault, verbose=True)
    elapsed = time.time() - t0

    if n == 0:
        print("  ⚠  No vault cards found — run scripts/extract.py first")
        return False

    print()
    print(f"  Done in {elapsed:.1f}s — {n} cards indexed")
    return True


def cmd_check(root: Path) -> int:
    sep = "─" * 50
    print(f"\n{sep}")
    print(f"  Suit — MCP Config Check")
    print(sep)

    errors = _validate(root)
    if errors:
        for e in errors:
            print(f"  ✗  {e}")
        print(sep)
        return 1

    config_path = _claude_json_path()
    config = _load_config(config_path)
    project_key = str(root)
    entry = _current_entry(config, project_key)

    print(f"  Config  : {config_path}")
    print(f"  Project : {project_key}")
    print(f"  Python  : {sys.executable}")
    print(f"  Server  : {_server_path(root)}")
    print()

    if entry:
        print(f"  ✓  {MCP_NAME} registered")
        print(f"     command : {entry.get('command')}")
        print(f"     args    : {entry.get('args', [])}")
    else:
        print(f"  ✗  {MCP_NAME} NOT registered — run without --check to fix")

    mcp_dir = root / "mcp"
    sys.path.insert(0, str(mcp_dir))
    try:
        import embedder
        if embedder.CACHE_PATH.exists():
            kb = embedder.CACHE_PATH.stat().st_size // 1024
            print(f"  ✓  Embedding cache : {embedder.CACHE_PATH.name} ({kb}kb)")
            print(f"     Model           : {embedder.MODEL_NAME}")
        else:
            print("  ✗  Embedding cache : not built — run setup.py to build")
    except ImportError:
        pass

    print(sep)
    return 0 if entry else 1


def cmd_setup(root: Path) -> int:
    sep = "─" * 50
    print(f"\n{sep}")
    print(f"  Suit — MCP Setup")
    print(sep)

    errors = _validate(root)
    if errors:
        for e in errors:
            print(f"  ✗  {e}")
        print(sep)
        return 1

    config_path = _claude_json_path()
    config = _load_config(config_path)
    project_key = str(root)

    if config_path.exists():
        backup = config_path.with_name(".claude.json.bak-setup")
        shutil.copy2(config_path, backup)
        print(f"  Backed up → {backup.name}")

    existing = _current_entry(config, project_key)
    entry = _build_mcp_entry(root)

    config.setdefault("projects", {})
    config["projects"].setdefault(project_key, {})
    config["projects"][project_key].setdefault("mcpServers", {})
    config["projects"][project_key]["mcpServers"][MCP_NAME] = entry

    _save_config(config_path, config)

    action = "Updated" if existing else "Registered"
    print(f"  {action} {MCP_NAME} in {config_path}")
    print(f"  Python  : {entry['command']}")
    print(f"  Server  : {entry['args'][0]}")

    cmd_build_embeddings(root, sep)

    print()
    print(sep)
    print()
    print(f"  Restart Claude Code → '{MCP_NAME}' will appear in /mcp")
    print(f"  Tools: auto_context, get_card, brief, search, behavior_report ...")
    print(sep)
    return 0


def cmd_embeddings_only(root: Path) -> int:
    sep = "─" * 50
    print(f"\n{sep}")
    print(f"  Suit — Rebuild Semantic Index")
    print(sep)
    ok = cmd_build_embeddings(root, sep)
    print(sep)
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check", action="store_true",
        help="verify current state without modifying anything",
    )
    group.add_argument(
        "--embeddings-only", action="store_true",
        help="rebuild semantic index without touching MCP config",
    )
    args = parser.parse_args()

    root = _project_root()
    if args.check:
        sys.exit(cmd_check(root))
    elif args.embeddings_only:
        sys.exit(cmd_embeddings_only(root))
    else:
        sys.exit(cmd_setup(root))


if __name__ == "__main__":
    main()
