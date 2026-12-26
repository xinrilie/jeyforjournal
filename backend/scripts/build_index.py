"""Build the prebuilt search index committed at repo-root/index."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR / "src"))

from jejak.embeddings import LocalEmbedder  # noqa: E402
from jejak.indexer import Indexer  # noqa: E402
from jejak.vault import parse_vault_dir  # noqa: E402


def main() -> None:
    repo_root = BACKEND_DIR.parent
    vault_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else repo_root / "vault"
    out_dir = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else repo_root / "index"
    notes = parse_vault_dir(vault_dir)
    indexer = Indexer(embedder=LocalEmbedder(), index_dir=out_dir, batch_size=32)
    indexer.index(notes)
    print(f"Indexed {len(notes)} notes into {out_dir}")


if __name__ == "__main__":
    main()
