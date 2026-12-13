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


_SCOPES = (*_DEFINITIONS, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _uses(tree, *, receivers=False):
    """Yield syntactic accesses with lexical identity, not inferred object identity."""
    stack = [(tree, (), None)]
    while stack:
        node, scopes, parent = stack.pop()
        scope = scopes[-1] if scopes else tree
        if isinstance(node, ast.arg):
            yield node.arg, "write", node.lineno, scopes, scope
        if isinstance(node, (ast.Name, ast.Attribute)):
            symbol = _name(node)
            receiver = isinstance(parent, ast.Attribute) and parent.value is node
            if symbol and (receivers or not receiver) and (isinstance(node, ast.Name) or "." in symbol):
                line = node.end_lineno if isinstance(node, ast.Attribute) else node.lineno
                if isinstance(parent, ast.AugAssign) and parent.target is node:
                    yield symbol, "read", line, scopes, scope
                access = "write" if isinstance(node.ctx, ast.Store) else "delete" if isinstance(node.ctx, ast.Del) else "read"
                yield symbol, access, line, scopes, scope
        inner = scopes + (node,) if isinstance(node, _SCOPES) else scopes
        for child in ast.iter_child_nodes(node):
            stack.append((child, inner, node))


def _data_references(repo, commit, path, lines, tree, line, expand):
    targets = sorted((u for u in _uses(tree) if u[2] == line and u[0] not in {"self", "cls"}),
                     key=lambda u: (u[1] == "read", "." not in u[0]))
    selected = {}
    for symbol, _, _, scopes, scope in targets:
        owner = next((s for s in reversed(scopes) if isinstance(s, ast.ClassDef)), None)
        selected.setdefault(symbol, (scope, owner))
    limited = len(selected) > 4
    selected = dict(islice(selected.items(), 4))
    if not selected:
        return [], limited
    ranked = []
    seen = set()

    def collect(filename, source, module):
        for symbol, access, number, scopes, scope in _uses(module, receivers=True):
            key = (filename, number, symbol, access, scope)
            if symbol not in selected or key in seen:
                continue
            origin, owner = selected[symbol]
            attr = "." in symbol
            if origin is scope:
                distance = 0
            elif attr and owner and symbol.startswith(("self.", "cls.")):
                cls = next((s for s in reversed(scopes) if isinstance(s, ast.ClassDef)), None)
                if cls is owner:
                    distance = 1
                elif cls and (cls.name in {_name(b).split(".")[-1] for b in owner.bases}
                              or owner.name in {_name(b).split(".")[-1] for b in cls.bases}):
                    distance = 2
                else:
                    continue
            elif attr and symbol.startswith(("self.", "cls.")):
                continue
            elif not attr and origin is tree and module is tree:
                distance = 3  # May be shadowed in a function.
            else:
                continue
            seen.add(key)
            label = ".".join(getattr(s, "name", "<local>") for s in scopes) or "<module>"
            priority = (access != "read", list(selected).index(symbol), distance, filename != path, number)
            ranked.append((priority, {"path": filename, "line": number, "scope": label[:120],
                           "symbol": symbol[:100], "access": access, "candidate": attr or distance != 0,
                           "source": source[number - 1].strip()[:160]}))

    collect(path, lines, tree)
    if expand and sum(priority[0] == 0 for priority, _ in ranked) < 12:
        key = next((s for s in selected if s.startswith(("self.", "cls."))), None)
        if key:
            paths = list(islice(repo.python_paths_containing(commit, key.split(".")[-1]), 9))
            limited |= len(paths) > 8
            for other in paths[:8]:
                if other == path:
                    continue
                try:
                    collect(other, *_parse(repo, commit, other))
                except (RepositoryError, SyntaxError, ValueError, RecursionError):
                    limited = True
    ranked.sort(key=lambda item: item[0])
    return [item for _, item in ranked[:12]], limited or len(ranked) > 12


def review_leads(repo: Repository, commit: str, path: str, ranges: list[list[int]]) -> list[dict]:
    """Bounded, head-only hypotheses for already supplied changes. Never mark them verified."""
    try:
        lines, tree = _parse(repo, commit, path)
    except (RepositoryError, SyntaxError, ValueError, RecursionError):
        return []

    def changed(n):
        return any(start <= n <= end for start, end in ranges)

    leads = []
    writes = {}
    bindings = {}
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name):
                bindings[(_name(node.value), node.value.end_lineno)] = (targets[0].id, targets[0].lineno)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and changed(node.end_lineno):
            if isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"}:
                writes.setdefault(_name(node), node.end_lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("__") and (
                node.name.endswith("__") and node.name != "__init__"
                and any(start <= node.end_lineno and end >= node.lineno for start, end in ranges)):
            leads.append({"kind": "protocol", "line": node.lineno, "method": node.name[:80]})
        elif isinstance(node, ast.Try) and node.handlers and any(
                start <= node.handlers[-1].lineno and end >= node.lineno for start, end in ranges):
            leads.append({"kind": "exception_boundary", "line": node.lineno,
                          "handler": node.handlers[0].lineno})

    # Follow a simple assignment one more step within its method. A later assignment
    # stops the scan. Control flow and runtime receiver identity remain uncertain.
    local_names = {local for (symbol, _), (local, _) in bindings.items() if symbol in writes}
    if not local_names:
        return leads[:3]
    accesses = {}
    owners = {}
    for name, access, n, _, scope in _uses(tree, receivers=True):
        if name in local_names:
            accesses.setdefault((name, scope), []).append((n, access))
            if access == "write":
                owners[name, n] = scope
    for symbol, line in islice(writes.items(), 3):
        refs, _ = _data_references(repo, commit, path, lines, tree, line, False)
        for ref in refs:
            if ref["symbol"] != symbol or ref["access"] != "read" or ref["line"] == line:
                continue
            start = ref["line"]
            binding = bindings.get((symbol, start))
            if binding is None:
                continue
            uses = sorted((n, access) for n, access in accesses.get((binding[0], owners.get(binding)), ())
                          if start < n <= start + 12)
            consumers = []
            for n, access in uses:
                if access != "read":
                    break
                if not consumers or consumers[-1]["line"] != n:
                    consumers.append({"line": n, "source": lines[n - 1].strip()[:120]})
                if len(consumers) == 3:
                    break
            if consumers:
                leads.insert(0, {"kind": "attribute_consumer", "line": line, "read": ref, "uses": consumers})
                break
        if leads and leads[0]["kind"] == "attribute_consumer":
            break
    return leads[:3]


def inspect_python(repo: Repository, commit: str, path: str, line: int, *, references: bool) -> dict:
    lines, tree = _parse(repo, commit, path)
    if not 1 <= line <= len(lines):
        raise ValueError(f"Line {line} is outside {path}.")
    definitions = []
    for node in ast.walk(tree):
        if isinstance(node, _DEFINITIONS) and node.end_lineno is not None:
            start = min([node.lineno, *(item.lineno for item in node.decorator_list)])
            if start <= line <= node.end_lineno:
                definitions.append((start, node.end_lineno, node))
    uses, limited = _data_references(repo, commit, path, lines, tree, line, references)
    if not definitions:
        return {"path": path, "symbol": "<module>", "start_line": line, "end_line": line,
                "source": lines[line - 1][:160], "shortened": len(lines[line - 1]) > 160,
                "caller_candidates": [], "data_references": uses, "data_references_limited": limited}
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
        "data_references": uses, "data_references_limited": limited,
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
        except (RepositoryError, ValueError, SyntaxError, RecursionError):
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
