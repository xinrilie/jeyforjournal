"""Parse an Obsidian vault (markdown notes) into indexable Note objects."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

SKIP_DIRS = {".obsidian", ".trash", ".git", "graphify-out", "__MACOSX", "backend"}
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)")


@dataclass(slots=True)
class Note:
    path: str
    title: str
    body: str
    tags: tuple[str, ...]
    links: tuple[str, ...]


def _normalize_tags(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(t.strip() for t in value.split(",") if t.strip())
    if isinstance(value, list):
        return tuple(str(t).strip() for t in value if str(t).strip())
    return ()


def parse_markdown(path: str, raw: str) -> Note:
    """Parse one markdown file: YAML frontmatter, H1 title fallback, wikilinks."""
    raw = raw.replace("\r\n", "\n")
    frontmatter: dict[str, object] = {}
    body = raw
    match = FRONTMATTER_RE.match(raw)
    if match:
        try:
            loaded = yaml.safe_load(match.group(1))
            if isinstance(loaded, dict):
                frontmatter = loaded
        except yaml.YAMLError:
            frontmatter = {}
        body = raw[match.end():]
    body = body.strip()

    title = str(frontmatter.get("title") or "").strip()
    if not title:
        h1 = H1_RE.search(body)
        title = h1.group(1).strip() if h1 else PurePosixPath(path).stem

    links = tuple(dict.fromkeys(m.strip() for m in WIKILINK_RE.findall(body) if m.strip()))
    return Note(
        path=path,
        title=title,
        body=body,
        tags=_normalize_tags(frontmatter.get("tags")),
        links=links,
    )


def parse_vault_dir(root: Path) -> list[Note]:
    """Parse every .md file under root, skipping hidden/tool folders."""
    notes: list[Note] = []
    for file in sorted(root.rglob("*.md")):
        rel = file.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        notes.append(parse_markdown(rel.as_posix(), file.read_text(encoding="utf-8", errors="ignore")))
    return notes


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for word in paragraph.split():
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, max_chars: int = 1500) -> list[str]:
    """Split markdown-ish text on blank lines, then words, keeping chunks <= max_chars."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current = ""
    for paragraph in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not paragraph:
            continue
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long(paragraph, max_chars))
            continue
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph
    if current:
        chunks.append(current)
    return chunks


def _detect_root_prefix(names: list[str]) -> str:
    parts = [PurePosixPath(n).parts for n in names if "/" in n]
    if not parts:
        return ""
    firsts = {p[0] for p in parts}
    if len(firsts) != 1:
        return ""
    first = next(iter(firsts))
    if any(len(p) < 2 for p in parts):
        return ""
    return f"{first}/"


def extract_vault_zip(zip_path: Path, dest: Path, root_prefix: str | None = None) -> list[Note]:
    """Safely extract markdown files from a zip and parse them. Rejects path traversal."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        entries = [i for i in zf.infolist() if not i.is_dir()]
        for info in entries:
            rel = PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Zip tidak aman: {info.filename}")

        if root_prefix is None:
            md_names = [i.filename for i in entries if i.filename.lower().endswith(".md")]
            root_prefix = _detect_root_prefix(md_names)

        for info in entries:
            if not info.filename.lower().endswith(".md"):
                continue
            name = info.filename
            if root_prefix and name.startswith(root_prefix):
                name = name[len(root_prefix):]
            rel = PurePosixPath(name)
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            target = dest / Path(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
    return parse_vault_dir(dest)
