"""Bounded Python source investigation against one Git revision."""

from __future__ import annotations

import ast
from itertools import islice

from .workspace import Repository, RepositoryError


_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_MAX_SOURCE = 512 * 1024
_MAX_DEFINITION = 5000
_MAX_FILES = 24
_MAX_REFERENCES = 16


def _parse(repo: Repository, commit: str, path: str) -> tuple[list[str], ast.Module]:
    lines = repo.source_lines(commit, path, max_bytes=_MAX_SOURCE)
    return lines, ast.parse("\n".join(lines).lstrip("\ufeff"), filename=path)


def _name(expression: ast.expr) -> str:
    if isinstance(expression, ast.Name):
        return expression.id
    if isinstance(expression, ast.Attribute):
        owner = _name(expression.value)
        return f"{owner}.{expression.attr}" if owner else expression.attr
    return ""


def inspect_python(repo: Repository, commit: str, path: str, line: int, *, references: bool) -> dict:
    lines, tree = _parse(repo, commit, path)
    if line > len(lines):
        raise ValueError(f"Line {line} is outside {path}.")
    definitions = []
    for node in ast.walk(tree):
        if isinstance(node, _DEFINITIONS) and node.end_lineno is not None:
            start = min([node.lineno, *(item.lineno for item in node.decorator_list)])
            if start <= line <= node.end_lineno:
                definitions.append((start, node.end_lineno, node))
    if not definitions:
        raise ValueError("There is no enclosing Python definition. Use a source window for module-level code.")
    start, end, definition = min(definitions, key=lambda item: item[1] - item[0])
    text = "\n".join(f"{index} | {lines[index - 1]}" for index in range(start, end + 1))
    called = sorted({name for node in ast.walk(definition) if isinstance(node, ast.Call) and (name := _name(node.func))})
    enclosing_classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
                         and node.end_lineno is not None and node.lineno <= start <= node.end_lineno]
    owner = min(enclosing_classes, key=lambda node: node.end_lineno - node.lineno, default=None)
    bases = [name for base in owner.bases if (name := _name(base))] if owner else []
    peers = [{"name": node.name, "line": node.lineno} for node in owner.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not definition] if owner else []
    callers, scoped = _references(repo, commit, definition.name, path) if references else ([], False)
    return {
        "path": path, "symbol": definition.name, "start_line": start, "end_line": end,
        "source": text[:_MAX_DEFINITION], "shortened": len(text) > _MAX_DEFINITION,
        "calls": called[:24], "caller_candidates": callers, "reference_search_limited": scoped,
        "enclosing_class": owner.name if owner and owner is not definition else None,
        "base_classes": bases[:12], "peer_methods": peers[:16],
    }


def _references(repo: Repository, commit: str, name: str, definition_path: str) -> tuple[list[dict], bool]:
    paths = list(islice(repo.python_paths_containing(commit, name), _MAX_FILES + 1))
    matches = []
    for path in paths[:_MAX_FILES]:
        try:
            lines, tree = _parse(repo, commit, path)
        except (RepositoryError, ValueError, SyntaxError):
            continue
        aliases = {name}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                aliases.update(alias.asname for alias in node.names if alias.name == name and alias.asname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                expressions, kind = [node.func], "call"
            elif isinstance(node, ast.ClassDef):
                expressions, kind = node.bases, "subclass"
            else:
                continue
            for expression in expressions:
                called = _name(expression)
                if called.rsplit(".", 1)[-1] in aliases:
                    matches.append({"path": path, "line": node.lineno, "call": called, "kind": kind,
                                    "source": lines[node.lineno - 1].strip()[:220],
                                    "other_file": path != definition_path})
                    if len(matches) == _MAX_REFERENCES:
                        return matches, True
    return matches, len(paths) > _MAX_FILES
