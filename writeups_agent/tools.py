"""Tool definitions the model can call, and the code that runs them.

Tool results are returned as compact JSON/text so the model gets exactly the
fields it needs to choose what to read next and how to cite it.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from .corpus import Corpus
from .search import SearchIndex

MAX_READ_CHARS = 12_000


def tool_schemas(categories: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "name": "search_writeups",
            "description": (
                "Keyword (BM25) search over every section of the writeups. Returns the best-matching "
                "sections with note ids, section headings and a snippet. Keyword search misses synonyms, "
                "so if results look off, search again with different words (tool names, commands, "
                "challenge names) before concluding something isn't covered."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords, e.g. 'robots.txt hidden pages' or 'wireshark udp stream'."},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                    "category": {"type": "string", "enum": categories, "description": "Optional: restrict to one CTF category."},
                },
                "required": ["query"],
            },
        },
        {
            "name": "read_writeup",
            "description": (
                "Read a writeup in full, or one section of it, by note id (as returned by search_writeups "
                "or list_writeups). Read before answering: snippets alone are not enough to cite."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "note_id": {"type": "string"},
                    "section": {"type": "string", "description": "Optional section heading, e.g. 'Solution' or 'Key Takeaways'."},
                },
                "required": ["note_id"],
            },
        },
        {
            "name": "list_writeups",
            "description": "List writeups (id, title, category, level). Use for questions about coverage, like 'which forensics challenges have I done?'.",
            "input_schema": {
                "type": "object",
                "properties": {"category": {"type": "string", "enum": categories}},
            },
        },
    ]


class ToolError(Exception):
    """An error the model should see and recover from (bad id, unknown section)."""


class Toolbox:
    def __init__(self, corpus: Corpus, index: SearchIndex | None = None):
        self.corpus = corpus
        self.index = index or SearchIndex(corpus)
        self.schemas = tool_schemas(corpus.categories())

    def run(self, name: str, args: dict[str, Any]) -> str:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            raise ToolError(f"Unknown tool '{name}'")
        try:
            return handler(**args)
        except KeyError as e:
            raise ToolError(str(e.args[0]) if e.args else str(e)) from e
        except TypeError as e:
            raise ToolError(f"Bad arguments for {name}: {e}") from e

    def _search_writeups(self, query: str, top_k: int = 5, category: str | None = None) -> str:
        hits = self.index.search(query, top_k=max(1, min(int(top_k), 10)), category=category)
        if not hits:
            return json.dumps({"results": [], "note": "No matches. Try other keywords."})
        return json.dumps({"results": [asdict(h) for h in hits]}, ensure_ascii=False)

    def _read_writeup(self, note_id: str, section: str | None = None) -> str:
        text = self.corpus.get(note_id).render(section)
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + "\n…[truncated: read a specific section for the rest]"
        return text

    def _list_writeups(self, category: str | None = None) -> str:
        wanted = category.lower().replace("_", " ") if category else None
        rows = [
            {"id": n.id, "title": n.title, "category": n.category, "level": n.level}
            for n in self.corpus.notes.values()
            if not wanted or (n.category or "").lower() == wanted
        ]
        return json.dumps({"count": len(rows), "writeups": rows}, ensure_ascii=False)
