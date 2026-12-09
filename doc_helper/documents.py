"""Read-only listing, search, and excerpts from a directory of Markdown files."""

import io
import os
import stat
from collections import defaultdict, deque
from contextlib import contextmanager
from itertools import islice
from pathlib import Path, PurePosixPath, PureWindowsPath
from threading import Lock
from typing import Literal

from .markdown_index import MarkdownIndex


_LIST_LIMIT = 100
_SEARCH_LIMIT = 50
_ENTRY_LIMIT = 10_000
_SEARCH_FILE_LIMIT = 500
_SECTION_LIMIT = 8
_READ_CHUNK_CHARACTERS = 32 * 1024
_READ_LINES = 200
_READ_CHARACTERS = 20_000
_SNIPPET_CHARACTERS = 240


class Documents:
    def __init__(self, root: str | os.PathLike[str]):
        self._root = Path(root).resolve(strict=True)
        if not self._root.is_dir():
            raise NotADirectoryError("The documents root must be a directory")
        self._index = MarkdownIndex()
        self._index_lock = Lock()

    def list_docs(self, directory: str = ".") -> dict:
        """List the immediate subdirectories and Markdown files in a directory."""
        relative, target = self._directory(directory)
        names, truncated = self._directory_names(target, _ENTRY_LIMIT)
        directories = []
        documents = []

        for name in names:
            path = relative / name
            entry = self._entry(path)
            if entry is None:
                continue
            _, is_directory = entry
            if len(directories) + len(documents) == _LIST_LIMIT:
                truncated = True
                break
            results = directories if is_directory else documents
            results.append(path.as_posix())

        return {
            "directory": relative.as_posix(),
            "directories": directories,
            "documents": documents,
            "truncated": truncated,
        }

    def search_docs(
        self, query: str, directory: str = ".",
        mode: Literal["hybrid", "sections", "exact"] = "hybrid", path: str | None = None,
    ) -> dict:
        """Find ranked sections, exact lines, or both. A full HTTP(S) URL finds local references."""
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise ValueError("Search query must contain 1 to 2000 characters")
        if mode not in {"hybrid", "sections", "exact"}:
            raise ValueError("Search mode must be hybrid, sections or exact")

        if path is None:
            relative, folder = self._directory(directory)
            entries, truncated = self._search_entries(relative, folder)
        else:
            file_path, target = self._markdown_target(path)
            relative = file_path.parent
            entries, truncated = [(file_path.as_posix(), target)], False

        needle = query.casefold()
        paths = []
        matches = []
        indexed_paths = defaultdict(list)
        with self._index_lock:
            for visible_path, target in entries:
                if len(paths) <= _SEARCH_LIMIT and needle in visible_path.casefold():
                    paths.append(visible_path)
                try:
                    document = self._indexed_document(target)
                except OSError:
                    truncated = True
                    continue
                indexed_paths[str(target)].append(visible_path)
                if mode != "sections" and len(matches) <= _SEARCH_LIMIT:
                    for number, line in enumerate(document.lines, start=1):
                        snippet = _find_snippet(line, needle)
                        if snippet is not None:
                            matches.append({"path": visible_path, "line": number, "text": snippet})
                            if len(matches) > _SEARCH_LIMIT:
                                break
            sections, sections_cut = ([], False)
            if mode != "exact":
                sections, sections_cut = self._index.search(query, indexed_paths, _SECTION_LIMIT)
            if path is None and relative == PurePosixPath(".") and not truncated:
                for key in self._index.documents.keys() - indexed_paths.keys():
                    self._index.discard(key)

        return {
            "directory": relative.as_posix(),
            "query": query,
            "paths": paths[:_SEARCH_LIMIT],
            "matches": matches[:_SEARCH_LIMIT],
            "sections": sections,
            "truncated": truncated or sections_cut or len(paths) > _SEARCH_LIMIT or len(matches) > _SEARCH_LIMIT,
        }

    def list_sections(self, path: str, offset: int = 0, limit: int = 50) -> dict:
        """List Markdown headings with line ranges; use next_offset to continue."""
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Use a nonnegative offset and a limit from 1 to 100")
        relative, target = self._markdown_target(path)
        with self._index_lock:
            sections = self._indexed_document(target).sections
            page = [section.describe() for section in sections[offset:offset + limit]]
        return {
            "path": relative.as_posix(),
            "sections": page,
            "next_offset": offset + limit if offset + limit < len(sections) else None,
        }

    def _search_entries(self, relative, target):
        pending = deque([(relative, target)])
        entries_left = _ENTRY_LIMIT
        files = []
        truncated = False

        while pending:
            if not entries_left:
                return files, True
            folder, resolved_folder = pending.popleft()
            try:
                names, directory_cut = self._directory_names(resolved_folder, entries_left)
            except OSError:
                if folder == relative:
                    raise
                truncated = True
                continue
            entries_left -= len(names)
            truncated = truncated or directory_cut
            for name in names:
                path = folder / name
                entry = self._entry(path)
                if entry is None:
                    continue
                resolved, is_directory = entry
                if is_directory:
                    if resolved == resolved_folder / name:
                        pending.append((path, resolved))
                else:
                    if len(files) == _SEARCH_FILE_LIMIT:
                        return files, True
                    files.append((path.as_posix(), resolved))
        return files, truncated

    def _indexed_document(self, target):
        key = str(target)
        current = self._index.documents.get(key)
        for _ in range(2):
            info = target.stat()
            signature = _file_signature(info) + (info.st_ctime_ns,)
            if current is not None and current.signature == signature:
                return current
            with self._open_markdown(target) as stream:
                started = _file_signature(os.fstat(stream.fileno()))
                with io.TextIOWrapper(stream, encoding="utf-8-sig", errors="replace") as reader:
                    content = reader.read()
                    finished = _file_signature(os.fstat(stream.fileno()))
            latest = target.stat()
            unchanged = signature == _file_signature(latest) + (latest.st_ctime_ns,)
            if unchanged and started == finished == signature[:-1]:
                return self._index.replace(key, signature, content)
        raise OSError("Document changed during indexing")

    def read_doc(self, path: str, start_line: int = 1, line_count: int = 100) -> dict:
        """Read a bounded line range, using one-based inclusive line numbers."""
        if type(start_line) is not int or start_line < 1:
            raise ValueError("start_line must be a positive integer")
        if type(line_count) is not int or line_count < 1:
            raise ValueError("line_count must be a positive integer")
        relative, target = self._markdown_target(path)

        last_line = start_line + min(line_count, _READ_LINES) - 1
        characters_left = _READ_CHARACTERS
        end_line = start_line - 1
        excerpt = []
        line_number = 1
        truncated = False
        with self._open_markdown(target) as stream, io.TextIOWrapper(
            stream, encoding="utf-8-sig", errors="replace"
        ) as reader:
            while piece := reader.readline(_READ_CHUNK_CHARACTERS):
                if line_number >= start_line:
                    if line_number > last_line or not characters_left:
                        truncated = True
                        break
                    excerpt.append(piece[:characters_left])
                    end_line = line_number
                    if len(piece) > characters_left:
                        truncated = True
                        break
                    characters_left -= len(piece)
                if piece.endswith("\n"):
                    line_number += 1

        return {
            "path": relative.as_posix(),
            "start_line": start_line,
            "end_line": end_line,
            "text": "".join(excerpt),
            "truncated": truncated,
        }

    @staticmethod
    def _relative_path(value):
        if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
            raise ValueError("Use a relative document path with forward slashes")
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or PureWindowsPath(value).drive:
            raise ValueError("Path must stay within the documents root")
        if os.name == "nt" and any(":" in part for part in path.parts):
            raise ValueError("Path must stay within the documents root")
        return path

    def _resolve(self, relative):
        try:
            target = (self._root / relative).resolve(strict=True)
        except RuntimeError as error:
            raise ValueError("Path cannot be resolved") from error
        if not target.is_relative_to(self._root):
            raise ValueError("Path must stay within the documents root")
        return target

    def _directory(self, value):
        relative = self._relative_path(value)
        target = self._resolve(relative)
        if not target.is_dir():
            raise NotADirectoryError("Document directory not found")
        return relative, target

    def _entry(self, relative):
        try:
            self._relative_path(relative.as_posix())
            target = self._resolve(relative)
            mode = target.stat().st_mode
        except (OSError, ValueError):
            return None
        if stat.S_ISDIR(mode):
            return target, True
        if stat.S_ISREG(mode) and relative.suffix.lower() == target.suffix.lower() == ".md":
            return target, False
        return None

    def _directory_names(self, target, limit):
        with self._open_target(target, directory=True) as location:
            with os.scandir(location) as entries:
                names = [entry.name for entry in islice(entries, limit + 1)]
        return sorted(names[:limit], key=lambda name: (name.casefold(), name)), len(names) > limit

    def _markdown_target(self, path):
        relative = self._relative_path(path)
        if relative.suffix.lower() != ".md":
            raise ValueError("Only Markdown (.md) files can be read")
        target = self._resolve(relative)
        if target.suffix.lower() != ".md" or not target.is_file():
            raise FileNotFoundError("Markdown file not found")
        return relative, target

    @contextmanager
    def _open_markdown(self, target):
        with self._open_target(target, directory=False) as location:
            if isinstance(location, int):
                if not stat.S_ISREG(os.fstat(location).st_mode):
                    raise FileNotFoundError("Markdown file not found")
                stream = os.fdopen(location, "rb", closefd=False)
            else:
                stream = location.open("rb")
            with stream:
                yield stream

    @contextmanager
    def _open_target(self, target, *, directory):
        if os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd:
            yield target
            return

        # Open each resolved component from the root descriptor. A symlink
        # substituted after path validation cannot redirect an open call.
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        parts = target.relative_to(self._root).parts
        descriptor = os.open(self._root, directory_flags)
        try:
            for index, part in enumerate(parts):
                flags = directory_flags if directory or index < len(parts) - 1 else file_flags
                next_descriptor = os.open(part, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = next_descriptor
            yield descriptor
        finally:
            os.close(descriptor)


def _file_signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _find_snippet(line, needle):
    folded = line.casefold()
    offset = folded.find(needle)
    if offset < 0:
        return None
    if len(line) <= _SNIPPET_CHARACTERS:
        return line
    if len(folded) != len(line):
        # Some characters, such as ß, expand when case-folded.
        for index, character in enumerate(line):
            offset -= len(character.casefold())
            if offset < 0:
                offset = index
                break
    start = max(0, offset - 30)
    if start == 0:
        return line[: _SNIPPET_CHARACTERS - 1] + "…"
    end = start + _SNIPPET_CHARACTERS - 2
    if end >= len(line):
        return "…" + line[start:]
    return "…" + line[start:end] + "…"
