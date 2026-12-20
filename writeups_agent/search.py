"""BM25 keyword search over writeup sections.

Plain BM25 is deliberately simple: the vault is small, results are
explainable, and it needs no embedding API or vector database. The agent
compensates for keyword search's blind spots by rephrasing and searching
again, which is part of what the eval measures.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .corpus import Corpus

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = set(
    "a an and are as at be but by can do does for from how i if in into is it its of on or so that the "
    "their then there this to was what when where which who why will with you your my me did use used using".split()
)


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        # Light stemming so "cookies"/"cookie" and "files"/"file" match.
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


@dataclass
class Hit:
    note_id: str
    title: str
    category: str | None
    section: str
    score: float
    snippet: str


class SearchIndex:
    def __init__(self, corpus: Corpus, k1: float = 1.4, b: float = 0.75):
        self.corpus = corpus
        self.k1, self.b = k1, b
        self.docs: list[tuple[str, str]] = []  # (note_id, section heading)
        self.tfs: list[Counter] = []
        self.lengths: list[int] = []
        df: Counter = Counter()
        for note in corpus.notes.values():
            # Title, category and tags are repeated into every section so a
            # query like "vault door" or "forensics" finds the right note.
            header = " ".join([note.title] * 2 + [note.category or ""] + note.tags)
            for section in note.sections:
                tokens = tokenize(f"{header} {section.heading} {section.text}")
                tf = Counter(tokens)
                self.docs.append((note.id, section.heading))
                self.tfs.append(tf)
                self.lengths.append(len(tokens))
                df.update(tf.keys())
        n = len(self.docs)
        self.avg_len = sum(self.lengths) / max(n, 1)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _score(self, i: int, terms: list[str]) -> float:
        tf, length = self.tfs[i], self.lengths[i]
        score = 0.0
        for t in terms:
            f = tf.get(t)
            if f:
                score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
        return score

    def search(self, query: str, top_k: int = 5, category: str | None = None, per_note: int = 2) -> list[Hit]:
        terms = tokenize(query)
        if not terms:
            return []
        wanted_cat = category.lower().replace("_", " ") if category else None
        scored = []
        for i, (note_id, _heading) in enumerate(self.docs):
            note = self.corpus.notes[note_id]
            if wanted_cat and (note.category or "").lower() != wanted_cat:
                continue
            s = self._score(i, terms)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)

        hits: list[Hit] = []
        seen: Counter = Counter()
        for s, i in scored:
            note_id, heading = self.docs[i]
            if seen[note_id] >= per_note:  # keep results diverse across notes
                continue
            seen[note_id] += 1
            note = self.corpus.notes[note_id]
            text = note.section(heading).text
            hits.append(Hit(note_id, note.title, note.category, heading, round(s, 2), _snippet(text, terms)))
            if len(hits) >= top_k:
                break
        return hits


def _snippet(text: str, terms: list[str], width: int = 280) -> str:
    flat = " ".join(text.split())
    lower = flat.lower()
    positions = [lower.find(t) for t in terms if lower.find(t) >= 0]
    start = max(min(positions) - 60, 0) if positions else 0
    snippet = flat[start : start + width]
    return ("…" if start else "") + snippet + ("…" if start + width < len(flat) else "")
