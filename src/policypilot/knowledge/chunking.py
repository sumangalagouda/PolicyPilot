"""Load policy clauses from data/policies/*.md and split them into chunks.

Strategies (pass as a string to make_chunks):
  clause        one chunk per clause (baseline)
  group:N       merge consecutive clauses of one file until N characters
  window:N      fixed N-character windows with 20% overlap, ignoring clause boundaries
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from policypilot.config import DATA_DIR

POLICY_DIR = DATA_DIR / "policies"
_CLAUSE_RE = re.compile(
    r"^## ([A-Z]{3}-\d{3})[ \t]+(.+?)[ \t]*\n(.*?)(?=^## |\Z)", re.M | re.S
)


@dataclass(frozen=True)
class Clause:
    clause_id: str
    title: str
    body: str
    category: str  # taken from the file name, e.g. "travel"

    @property
    def text(self) -> str:
        return f"{self.title}. {self.body}"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    clause_ids: tuple[str, ...]
    category: str


def load_clauses(policy_dir: Optional[Path] = None) -> list[Clause]:
    clauses: list[Clause] = []
    for path in sorted((policy_dir or POLICY_DIR).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for m in _CLAUSE_RE.finditer(text):
            clauses.append(Clause(m.group(1), m.group(2), " ".join(m.group(3).split()), path.stem))
    return clauses


def _by_category(clauses: list[Clause]) -> dict[str, list[Clause]]:
    groups: dict[str, list[Clause]] = {}
    for c in clauses:
        groups.setdefault(c.category, []).append(c)
    return groups


def chunk_by_clause(clauses: list[Clause]) -> list[Chunk]:
    return [Chunk(c.clause_id, c.text, (c.clause_id,), c.category) for c in clauses]


def chunk_grouped(clauses: list[Clause], max_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for category, items in _by_category(clauses).items():
        buf: list[Clause] = []
        n = 0

        def flush() -> None:
            nonlocal buf, n
            if buf:
                chunks.append(Chunk(
                    f"{category}-g{n}",
                    "\n\n".join(c.text for c in buf),
                    tuple(c.clause_id for c in buf),
                    category,
                ))
                n += 1
                buf = []

        for c in items:
            joined_len = sum(len(x.text) for x in buf) + len(c.text) + 2 * len(buf)
            if buf and joined_len > max_chars:
                flush()
            buf.append(c)
        flush()
    return chunks


def chunk_windows(clauses: list[Clause], size: int, overlap_ratio: float = 0.2) -> list[Chunk]:
    step = max(1, int(size * (1 - overlap_ratio)))
    chunks: list[Chunk] = []
    for category, items in _by_category(clauses).items():
        text = ""
        spans: list[tuple[int, int, str]] = []
        for c in items:
            start = len(text)
            text += c.text
            spans.append((start, len(text), c.clause_id))
            text += "\n\n"
        text = text.rstrip()
        n, start = 0, 0
        while True:
            end = min(start + size, len(text))
            ids = tuple(cid for s, e, cid in spans if s < end and e > start)
            chunks.append(Chunk(f"{category}-w{n}", text[start:end], ids, category))
            n += 1
            if end >= len(text):
                break
            start += step
    return chunks


def make_chunks(clauses: list[Clause], strategy: str) -> list[Chunk]:
    kind, _, arg = strategy.partition(":")
    if kind == "clause" and not arg:
        return chunk_by_clause(clauses)
    if kind == "group" and arg.isdigit():
        return chunk_grouped(clauses, int(arg))
    if kind == "window" and arg.isdigit():
        return chunk_windows(clauses, int(arg))
    raise ValueError(f"unknown chunking strategy: {strategy!r}")