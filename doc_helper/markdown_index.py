"""Index Markdown sections and HTTP(S) references for local retrieval."""

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit
from weakref import finalize

from markdown_it import MarkdownIt


_CHUNK_LINES = 80
_CHUNK_CHARACTERS = 4_000
_LINK_LIMIT = 5
_WORD = re.compile(r"[^\W_]+")
_URL_NORMALIZER = MarkdownIt()


@dataclass(frozen=True)
class Section:
    headings: tuple[str, ...]
    start: int
    end: int

    def describe(self):
        return {"headings": [heading[:200] for heading in self.headings],
                "start_line": self.start, "end_line": self.end}


@dataclass(frozen=True)
class Reference:
    url: str
    label: str
    start: int
    end: int


@dataclass(frozen=True)
class Chunk:
    section: Section
    start: int
    end: int
    references: tuple[Reference, ...]

    def describe(self, path, snippet, url, section_references):
        local = self.references
        if url:
            local = sorted(local, key=lambda reference: reference.url != url)
        unique_links = dict.fromkeys((ref.url, ref.label) for ref in (*local, *section_references))
        return {
            **self.section.describe(),
            "path": path,
            "start_line": self.start,
            "end_line": self.end,
            "text": snippet[:240],
            "links": [{"url": link, "label": label[:200]}
                      for link, label in list(unique_links)[:_LINK_LIMIT]],
            "links_truncated": len(unique_links) > _LINK_LIMIT,
        }


@dataclass(frozen=True)
class IndexedDocument:
    signature: tuple
    lines: list[str]
    sections: list[Section]
    chunks: list[Chunk]
    url_chunks: dict[str, list[int]]
    section_references: dict[int, tuple[Reference, ...]]


class MarkdownIndex:
    """An in-process cache. Documents serializes access while updating and searching."""

    def __init__(self):
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        finalize(self, self._db.close)
        self._markdown = MarkdownIt("commonmark", {"linkify": True}).enable("linkify")
        self._db.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5("
            "document UNINDEXED, position UNINDEXED, headings, body, tokenize='unicode61')"
        )
        self.documents: dict[str, IndexedDocument] = {}

    def replace(self, key, signature, content):
        lines = content.split("\n")
        if lines[-1] == "":
            lines.pop()
        sections, references = _structure(self._markdown.parse(content), len(lines))
        chunks = []
        url_chunks = defaultdict(list)
        section_references = {}
        reference_start = 0
        for section in sections:
            section_links = {}
            for start, end in _chunk_ranges(lines, section):
                while reference_start < len(references) and references[reference_start].end < start:
                    reference_start += 1
                attached = []
                for index in range(reference_start, len(references)):
                    reference = references[index]
                    if reference.start > end:
                        break
                    if reference.end >= start:
                        attached.append(reference)
                for url in dict.fromkeys(reference.url for reference in attached):
                    url_chunks[url].append(len(chunks))
                chunks.append(Chunk(section, start, end, tuple(attached)))
                section_links.update(dict.fromkeys(attached))
            section_references[section.start] = tuple(section_links)

        rows = ((key, position, " ".join(chunk.section.headings),
                 "\n".join(lines[chunk.start - 1:chunk.end]))
                for position, chunk in enumerate(chunks))
        with self._db:
            if key in self.documents:
                self._db.execute("DELETE FROM chunks WHERE document = ?", (key,))
            self._db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)", rows)
        document = IndexedDocument(signature, lines, sections, chunks, dict(url_chunks), section_references)
        self.documents[key] = document
        return document

    def discard(self, key):
        with self._db:
            self._db.execute("DELETE FROM chunks WHERE document = ?", (key,))
        del self.documents[key]

    def search(self, query, paths, limit):
        """Return ranked chunks, or all matching occurrences of a specific URL up to the limit."""
        url = external_url(query.strip())
        if url:
            results = []
            for key, aliases in paths.items():
                document = self.documents[key]
                for position in document.url_chunks.get(url, ()):
                    chunk = document.chunks[position]
                    ref = next(ref for ref in chunk.references if ref.url == url)
                    for path in aliases:
                        if len(results) == limit:
                            return results, True
                        results.append(chunk.describe(path, ref.label or ref.url, url, ()))
            return results, False

        terms = list(dict.fromkeys(_WORD.findall(query.casefold())))[:16]
        if not terms or not paths:
            return [], False
        expression = " OR ".join(f'"{term}"' for term in terms)
        placeholders = ", ".join("?" for _ in paths)
        rows = self._db.execute(
            "SELECT document, position, snippet(chunks, 3, '', '', '…', 18) "
            f"FROM chunks WHERE chunks MATCH ? AND document IN ({placeholders}) "
            "ORDER BY bm25(chunks, 0, 0, 5, 1), document, position LIMIT ?",
            (expression, *paths, limit + 1),
        )
        results = []
        for key, position, snippet in rows:
            document = self.documents[key]
            chunk = document.chunks[position]
            references = document.section_references[chunk.section.start]
            for path in paths[key]:
                if len(results) == limit:
                    return results, True
                results.append(chunk.describe(path, snippet, None, references))
        return results, False


def external_url(value):
    """Match URLs by scheme/host and preserve path, query and fragment."""
    if not value or len(value) > 2000 or any(character.isspace() for character in value):
        return None
    try:
        parts = urlsplit(_URL_NORMALIZER.normalizeLink(value))
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
            return None
        return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path, parts.query, parts.fragment))
    except ValueError:
        return None


def _structure(tokens, line_count):
    headings = []
    references = []
    for position, token in enumerate(tokens):
        if token.type == "heading_open":
            headings.append((int(token.tag[1:]), token.map[0] + 1, tokens[position + 1].content))
        if token.type != "inline" or not token.children or not token.map:
            continue
        url = None
        label = []
        for child in token.children:
            if child.type == "link_open":
                url = external_url(child.attrGet("href"))
                label = []
            elif child.type == "link_close" and url:
                references.append(Reference(url, "".join(label), token.map[0] + 1, token.map[1]))
                url = None
            elif url and child.type in {"text", "code_inline", "image"}:
                label.append(child.content)
            elif url and child.type in {"softbreak", "hardbreak"}:
                label.append(" ")

    sections = []
    stack = []
    start = 1
    for level, line, title in headings:
        if start < line:
            sections.append(Section(tuple(name for _, name in stack), start, line - 1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        start = line
    if start <= line_count:
        sections.append(Section(tuple(name for _, name in stack), start, line_count))
    return sections, references


def _chunk_ranges(lines, section):
    start = section.start - 1
    while start < section.end:
        end = start
        paragraph_end = start
        size = 0
        while end < min(start + _CHUNK_LINES, section.end):
            length = len(lines[end]) + 1
            if end > start and size + length > _CHUNK_CHARACTERS:
                break
            size += length
            end += 1
            if lines[end - 1].strip() == "":
                paragraph_end = end
        if end < section.end and paragraph_end > start:
            end = paragraph_end
        yield start + 1, end
        start = end
