"""Lean import closure shared by FactGraph and standalone candidate verifiers."""

from __future__ import annotations

import re
from collections.abc import Iterator
from graphlib import TopologicalSorter

_TOKEN = re.compile(r"\s+|--[^\n]*|/-|(?:(?!/-|--)\S)+")
_COMMENT = re.compile(r"/-|-/")
_IDENT = re.compile(r"[^\W\d][\w']*")
_PATH = re.compile(r"Submission(?:/[A-Za-z_]\w*)*\.lean", re.ASCII)


def _tokens(source: str) -> Iterator[tuple[str, int]]:
    """Lex lazily so that strings and syntax in the body are never scanned."""
    pos = int(source.startswith("\ufeff"))
    while match := _TOKEN.match(source, pos):
        pos = match.end()
        token = match[0]
        if token == "/-":
            depth = 1
            for marker in _COMMENT.finditer(source, pos):
                depth += 1 if marker[0] == "/-" else -1
                if depth == 0:
                    pos = marker.end()
                    break
            else:
                raise ValueError("unterminated Lean header comment")
        elif not token.isspace() and not token.startswith("--"):
            yield token, match.start()


def _import_spans(source: str) -> Iterator[tuple[str, int, int]]:
    """Read the Lean 4 module header, rejecting unsupported module paths."""
    tokens = _tokens(source)
    token, _ = next(tokens, ("", 0))
    if token == "module":
        token, _ = next(tokens, ("", 0))
    if token == "prelude":
        token, _ = next(tokens, ("", 0))
    while True:
        if token == "public":
            token, _ = next(tokens, ("", 0))
        if token == "meta":
            token, _ = next(tokens, ("", 0))
        if token != "import":
            return
        name, start = next(tokens, ("", 0))
        if name == "all":
            name, start = next(tokens, ("", 0))
        parts = [
            p[1:-1] if p.startswith("«") and p.endswith("»") else p
            for p in name.split(".")
        ]
        if not all(_IDENT.fullmatch(p) for p in parts):
            raise ValueError(f"invalid or unsupported import {name!r}")
        yield ".".join(parts), start, start + len(name)
        token, _ = next(tokens, ("", 0))


def imports(source: str) -> list[str]:
    return [mod for mod, _, _ in _import_spans(source)]


def project_fact(source: str) -> str:
    """Relocate fact import paths only. Keep names, comments and bodies intact."""
    out = []
    cursor = 0
    for name, start, end in _import_spans(source):
        if re.fullmatch(r"Danus\.F_[0-9a-f]{16}", name):
            out.extend((source[cursor:start], "Submission." + name.split(".")[1]))
            cursor = end
    out.append(source[cursor:])
    return "".join(out)


def project_submission(files: dict[str, bytes]) -> dict[str, bytes]:
    """Select just the reachable Submission sources, without rewriting any bytes."""
    for path in files:
        if not _PATH.fullmatch(path):
            raise ValueError(f"unsafe Submission path {path!r}")

    pending = ["Submission.lean"]
    edges: dict[str, list[str]] = {}
    while pending:
        path = pending.pop()
        if path in edges:
            continue
        if path not in files:
            raise ValueError(f"missing required module {path}")
        edges[path] = []
        for name in imports(files[path].decode("utf-8")):
            root = name.partition(".")[0]
            if root in {"Challenge", "WorkspaceTest", "Solution", "Danus"}:
                raise ValueError(f"{path} imports forbidden module {name}")
            if root == "Submission":
                dep = name.replace(".", "/") + ".lean"
                edges[path].append(dep)
                pending.append(dep)

    # Iterative cycle detection also handles chains deeper than the recursion limit.
    TopologicalSorter(edges).prepare()
    return {path: files[path] for path in sorted(edges)}
