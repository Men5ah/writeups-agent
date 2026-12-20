"""Load an Obsidian/Quartz vault of Markdown writeups into searchable notes.

Each note is split into sections at its `##` headings so search results and
citations can point at a specific part of a writeup (e.g. "Key Takeaways")
rather than a whole file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Folders that hold scaffolding rather than real writeups.
DEFAULT_EXCLUDE_DIRS = {"Templates", ".obsidian", ".trash"}

# Spoiler handling: CTF flags and wargame passwords are hidden unless the
# caller opts in, so the agent explains *how* without handing out answers.
SPOILER_HEADING = re.compile(r"\b(flag|password)s?\b", re.IGNORECASE)
FLAG_PATTERN = re.compile(r"\b(pico(?:CTF)?|flag|CTF)\{[^}\s`\"']*\}?", re.IGNORECASE)
# Flags split across several places ("part 2/3 of the flag: t3ct1ve_0r_ju5t").
FLAG_PART = re.compile(r"(part \d+/\d+ of the flag:[ \t]*)[^\s*`]+", re.IGNORECASE)
# OverTheWire passwords: 32 alphanumerics with mixed case and a digit. MD5
# hashes (lowercase hex) don't match, so hash-cracking writeups stay readable.
OTW_PASSWORD = re.compile(r"\b(?=[A-Za-z0-9]*[a-z])(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{32}\b")
REDACTED_SECTION = "[spoiler hidden: run with --spoilers to show]"

FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
INLINE_FIELD = re.compile(r"^(Category|Level|Author|Tags):\s*(.*)$", re.MULTILINE)
HASHTAG = re.compile(r"#([A-Za-z][\w/-]*)")
WIKILINK = re.compile(r"!?\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")


@dataclass
class Section:
    heading: str
    text: str


@dataclass
class Note:
    id: str  # vault-relative path without ".md", used in citations
    title: str
    category: str | None
    level: str | None
    tags: list[str]
    sections: list[Section]
    links: list[str] = field(default_factory=list)

    def section(self, heading: str) -> Section | None:
        wanted = heading.strip().lower()
        for s in self.sections:
            if s.heading.lower() == wanted:
                return s
        for s in self.sections:  # fall back to a prefix match ("key" -> "Key Takeaways")
            if s.heading.lower().startswith(wanted):
                return s
        return None

    def render(self, heading: str | None = None) -> str:
        parts = [f"# {self.title}", f"id: {self.id}"]
        if self.category:
            parts.append(f"category: {self.category}")
        if self.level:
            parts.append(f"level: {self.level}")
        if self.tags:
            parts.append("tags: " + ", ".join(self.tags))
        sections = self.sections
        if heading:
            match = self.section(heading)
            if match is None:
                available = ", ".join(s.heading for s in self.sections)
                raise KeyError(f"No section '{heading}' in {self.id}. Sections: {available}")
            sections = [match]
        for s in sections:
            parts.append(f"\n## {s.heading}\n{s.text}")
        return "\n".join(parts)


def redact(text: str) -> str:
    text = FLAG_PATTERN.sub(lambda m: m.group(1) + "{[redacted]}", text)
    text = FLAG_PART.sub(lambda m: m.group(1) + "[redacted]", text)
    return OTW_PASSWORD.sub("[redacted]", text)


def _parse_frontmatter(raw: str) -> tuple[dict, str]:
    match = FRONTMATTER.match(raw)
    if not match:
        return {}, raw
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), raw[match.end():]


def _clean_hashtag(value: str) -> str:
    return value.strip().lstrip("#").replace("_", " ").strip()


def parse_note(raw: str, note_id: str, spoilers: bool = False) -> tuple[Note, bool]:
    """Parse one Markdown file. Returns the note and its `publish` flag."""
    meta, body = _parse_frontmatter(raw)
    publish = meta.get("publish", True) is not False

    title_match = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else Path(note_id).name

    fields = {k.lower(): v.strip() for k, v in INLINE_FIELD.findall(body)}
    category = _clean_hashtag(fields["category"]) if fields.get("category") else None
    level = meta.get("level") or (_clean_hashtag(fields["level"]) if fields.get("level") else None)

    tags: list[str] = []
    fm_tags = meta.get("tags") or []
    if isinstance(fm_tags, str):
        fm_tags = [fm_tags]
    tags.extend(str(t) for t in fm_tags)
    if fields.get("tags") and fields["tags"].lower() != "none":
        tags.extend(_clean_hashtag(t) for t in HASHTAG.findall(fields["tags"]))

    # Split on level-2 headings; text before the first one becomes "Overview".
    sections: list[Section] = []
    chunks = re.split(r"^##\s+(.+)$", body, flags=re.MULTILINE)
    preamble = chunks[0]
    if title_match:
        preamble = preamble.replace(title_match.group(0), "", 1)
    preamble = INLINE_FIELD.sub("", preamble)
    for heading, text in [("Overview", preamble)] + list(zip(chunks[1::2], chunks[2::2], strict=True)):
        heading = re.sub(r"[^\w\s'&/().,!?-]", "", heading).strip() or "Section"
        text = re.sub(r"^\s*---\s*$", "", text, flags=re.MULTILINE).strip()
        if not text:
            continue
        if not spoilers:
            text = REDACTED_SECTION if SPOILER_HEADING.search(heading) else redact(text)
        sections.append(Section(heading, text))

    links = sorted({m.strip() for m in WIKILINK.findall(body) if not m.lower().endswith((".png", ".jpg", ".gif"))})
    return Note(note_id, title, category, str(level) if level else None, tags, sections, links), publish


@dataclass
class Corpus:
    root: Path
    notes: dict[str, Note]

    def get(self, note_id: str) -> Note:
        key = note_id.strip().removesuffix(".md")
        if key in self.notes:
            return self.notes[key]
        # Accept a bare title or filename when it is unambiguous.
        matches = [n for n in self.notes.values() if n.title.lower() == key.lower() or Path(n.id).name.lower() == key.lower()]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"Unknown writeup id '{note_id}'. Use search_writeups or list_writeups to find valid ids.")

    def categories(self) -> list[str]:
        return sorted({n.category for n in self.notes.values() if n.category})


def load_corpus(
    root: str | Path,
    spoilers: bool = False,
    include_unpublished: bool = False,
    exclude_dirs: set[str] = DEFAULT_EXCLUDE_DIRS,
) -> Corpus:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Vault folder not found: {root}")
    notes: dict[str, Note] = {}
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root)
        if any(part in exclude_dirs for part in rel.parts[:-1]):
            continue
        note_id = rel.with_suffix("").as_posix()
        note, publish = parse_note(path.read_text(encoding="utf-8", errors="replace"), note_id, spoilers)
        if publish or include_unpublished:
            notes[note_id] = note
    if not notes:
        raise ValueError(f"No Markdown writeups found under {root}")
    return Corpus(root, notes)
