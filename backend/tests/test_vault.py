import zipfile
from pathlib import Path

import pytest

from jejak.vault import chunk_text, parse_markdown, parse_vault_dir, extract_vault_zip


def test_parse_markdown_reads_frontmatter_title_tags_links():
    raw = """---
title: Puasa Arafah
tags: [fiqih, puasa]
---
# Heading lain

Lihat [[Dalil Puasa|dalil]].

Isi catatan.
"""
    note = parse_markdown("Fiqih/Puasa.md", raw)

    assert note.title == "Puasa Arafah"
    assert note.tags == ("fiqih", "puasa")
    assert note.links == ("Dalil Puasa",)
    assert "Isi catatan." in note.body
    assert "---" not in note.body


def test_parse_markdown_falls_back_to_h1_then_stem():
    assert parse_markdown("A/B.md", "# Judul H1\n\nisi").title == "Judul H1"
    assert parse_markdown("A/B.md", "tanpa heading").title == "B"


def test_chunk_text_splits_long_text_and_skips_empty():
    assert chunk_text("   ") == []

    text = "a" * 100 + "\n\n" + "b" * 100
    chunks = chunk_text(text, max_chars=150)

    assert len(chunks) == 2
    assert all(len(c) <= 150 for c in chunks)


def test_chunk_text_splits_single_huge_paragraph():
    text = " ".join(["kata"] * 200)
    chunks = chunk_text(text, max_chars=100)

    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_parse_vault_dir_skips_hidden_and_non_markdown(tmp_path: Path):
    (tmp_path / "Fiqih").mkdir()
    (tmp_path / "Fiqih" / "Puasa.md").write_text("# Puasa\n\nisi", encoding="utf-8")
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "x.md").write_text("rahasia", encoding="utf-8")
    (tmp_path / "gambar.png").write_bytes(b"x")

    notes = parse_vault_dir(tmp_path)

    assert [n.path for n in notes] == ["Fiqih/Puasa.md"]


def test_extract_vault_zip_extracts_md_only_and_rejects_traversal(tmp_path: Path):
    zip_path = tmp_path / "vault.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("vault/Puasa.md", "# Puasa\n\nisi")
        zf.writestr("vault/skip.txt", "bukan md")
        zf.writestr("../evil.md", "jahat")

    with pytest.raises(ValueError):
        extract_vault_zip(zip_path, tmp_path / "out", "vault/")

    assert not (tmp_path / "evil.md").exists()


def test_extract_vault_zip_strips_root_prefix(tmp_path: Path):
    zip_path = tmp_path / "vault.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("vault/Fiqih/Puasa.md", "# Puasa\n\nisi")
        zf.writestr("vault/ignore.txt", "bukan md")

    notes = extract_vault_zip(zip_path, tmp_path / "out", "vault/")

    assert [n.path for n in notes] == ["Fiqih/Puasa.md"]
