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


def _scope_path(tree, target):
    """Return the ancestors of one expression, including its containing statement."""
    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            if child is target:
                path = [parent]
                while path[-1] is not tree:
                    path.append(parents[path[-1]])
                return path[::-1]
            parents[child] = parent
    return []


def _numeric_lead(tree, comparison):
    lead = {"kind": "numeric_boundary", "line": comparison.lineno,
            "expression": ast.unparse(comparison)[:160],
            "check": "Check approximate equality at rounding transitions across the actual threshold range."}
    names = {node.value.id for node in ast.walk(comparison)
             if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)}
    if not names:
        return lead
    # Show the source of a table, never import or evaluate repository code here.
    scopes = [s for s in _scope_path(tree, comparison) if isinstance(s, (ast.Module, *_DEFINITIONS))]
    for scope in reversed(scopes):
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = scope.args
            names.difference_update(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs))
        for stmt in reversed(scope.body):
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or stmt.lineno >= comparison.lineno:
                continue
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for target in targets:
                if not isinstance(target, ast.Name) or target.id not in names:
                    continue
                names.discard(target.id)
                if isinstance(stmt.value, (ast.List, ast.Tuple, ast.ListComp)):
                    lead["table"] = {"line": stmt.lineno, "source": ast.unparse(stmt)[:240]}
                    lead["check"] = (
                        f"Use the actual {target.id[:64]} table in a bounded loop. For integer inputs test "
                        "each threshold and its immediate neighbors at default precision. Compare the public "
                        "result on either side of every transition. Print compact mismatches, including input."
                    )
                    return lead
    return lead


def _attribute_origin(tree, target):
    path = _scope_path(tree, target)
    if not path or not isinstance(path[-1], (ast.Assign, ast.AnnAssign)):
        return {}
    stmt = path[-1]
    origin = {"store": ast.unparse(stmt)[:180]}
    method = next((s for s in reversed(path) if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if method is None:
        return origin
    for parent, child in zip(path, path[1:]):
        if isinstance(parent, ast.If) and method.lineno < parent.lineno:
            guard = ast.unparse(parent.test)[:150]
            origin["guard"] = guard if child in parent.body else f"not ({guard})"
    args = method.args
    params = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    rhs = _name(stmt.value) if stmt.value else ""
    if isinstance(stmt.value, ast.Attribute):
        # Restrict alias resolution to preceding, direct assignments in this method.
        for prev in reversed(method.body):
            if prev.lineno >= stmt.lineno or not isinstance(prev, (ast.Assign, ast.AnnAssign)):
                continue
            targets = prev.targets if isinstance(prev, ast.Assign) else [prev.target]
            if any(_name(t) == rhs for t in targets):
                origin["binding"] = ast.unparse(prev)[:140]
                rhs = _name(prev.value) if prev.value else ""
                break
    if rhs in params and rhs not in {"self", "cls"}:
        origin["candidate_parameter"] = rhs[:64]
    return origin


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
                writes.setdefault((_name(node), node.end_lineno), node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("__") and (
                node.name.endswith("__") and node.name != "__init__"
                and any(start <= node.end_lineno and end >= node.lineno for start, end in ranges)):
            leads.append({"kind": "protocol", "line": node.lineno, "method": node.name[:80],
                          "check": "Exercise a normal implicit consumer on the primary object through its "
                                   "termination boundary, without the higher-level wrapper."})
        elif (isinstance(node, ast.Compare) and any(isinstance(op, ast.Eq) for op in node.ops)
              and any(isinstance(expr, ast.BinOp) for expr in (node.left, *node.comparators))
              and any(start <= node.end_lineno and end >= node.lineno for start, end in ranges)):
            if len(leads) < 3:
                leads.append(_numeric_lead(tree, node))
        elif isinstance(node, ast.Try) and node.handlers and any(
                start <= node.handlers[-1].lineno and end >= node.lineno for start, end in ranges):
            call_lines = dict.fromkeys(child.lineno for stmt in node.body
                                       for child in ast.walk(stmt) if isinstance(child, ast.Call))
            leads.append({"kind": "exception_boundary", "line": node.lineno,
                          "handler": node.handlers[0].lineno,
                          "caught": [ast.unparse(h.type)[:64] if h.type else "*" for h in node.handlers[:3]],
                          "operations": [lines[n - 1].strip()[:120] for n in islice(call_lines, 3)],
                          "check": "Run two controls: invalid library input, then valid input with user code "
                                   "raising the caught type from inside the protected operation. "
                                   "Print type, message and cause. Does the user marker survive?"})

    # Follow a simple assignment one more step within its method. A later assignment
    # stops the scan. Control flow and runtime receiver identity remain uncertain.
    if not writes:
        return leads[:3]
    # The same spelling can identify unrelated attributes in distinct classes.
    # Limit investigation by owner and symbol, not by raw assignment count.
    names = {symbol for symbol, _ in writes}
    local_names = {local for (symbol, _), (local, _) in bindings.items() if symbol in names}
    accesses = {}
    owners = {}
    owners_by_line = {}
    for name, access, n, scopes, scope in _uses(tree, receivers=True):
        if access == "write" and (name, n) in writes:
            owners_by_line[n] = next((s for s in reversed(scopes) if isinstance(s, ast.ClassDef)), None)
        if name in local_names:
            accesses.setdefault((name, scope), []).append((n, access))
            if access == "write":
                owners[name, n] = scope
    targets = {}
    for (symbol, line), node in writes.items():
        targets.setdefault((symbol, owners_by_line.get(line)), node)
    for (symbol, _), target in islice(targets.items(), 3):
        line = target.end_lineno
        refs, _ = _data_references(repo, commit, path, lines, tree, line, False)
        direct = None
        for ref in refs:
            if ref["symbol"] != symbol or ref["access"] != "read" or ref["line"] == line:
                continue
            start = ref["line"]
            binding = bindings.get((symbol, start))
            if binding is None:
                # A return, call or condition can consume an attribute without a local alias.
                direct = direct or ref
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
        else:
            if direct:
                leads.insert(0, {"kind": "attribute_consumer", "line": line, "read": direct, "uses": []})
        if not leads or leads[0]["kind"] != "attribute_consumer":
            continue
        lead = leads[0]
        origin = _attribute_origin(tree, target)
        lead["origin"] = origin
        parameter = origin.get("candidate_parameter")
        if parameter and any("callable(" in use["source"] for use in lead["uses"]):
            lead["check"] = (f"Keep the store condition true. Supply a callable sentinel via the upstream "
                             f"parameter {parameter}, then exercise the consumer without overriding its value. "
                             "Record invocation count and exceptions, independently of the documented scalar case.")
        elif lead["read"]["scope"].endswith((".__next__", ".__iter__", ".__anext__")):
            lead["check"] = ("Compare the full sequence actually consumed against a plain iteration control. "
                             "Separate observations from consumption and show any duplicate or omitted item "
                             "in the consumed sequence before claiming a regression.")
        else:
            lead["check"] = ("Keep the store condition true and follow the assigned object into the consumer. "
                             "Check identity and observable side effects against a normal control.")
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
