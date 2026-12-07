"""Read and write YAML metadata at the top of a Markdown document."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MAX_HEADER_BYTES = 64 * 1024
_LEGACY_LINE = re.compile(r"([A-Za-z][A-Za-z0-9_-]*): +(.*)")


@dataclass
class FrontmatterResult:
    meta: dict[str, Any] = field(default_factory=dict)
    body: str = ""


class _FrontmatterLoader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("Aliases are not supported in Markdown frontmatter.")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError("Frontmatter keys must be strings.")
            if key in mapping:
                raise ValueError(f"Duplicate frontmatter key: {key}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def parse_frontmatter(content: str) -> FrontmatterResult:
    lines = content.splitlines(keepends=True)
    if not lines or lines[0].lstrip("\ufeff").rstrip() != "---":
        return FrontmatterResult(body=content)
    for idx, line in enumerate(lines[1:], 1):
        if line.rstrip() == "---":
            header = "".join(lines[1:idx])
            if len(header.encode("utf-8")) > MAX_HEADER_BYTES:
                raise ValueError("Markdown frontmatter exceeds the size limit.")
            try:
                meta = yaml.load(header, Loader=_FrontmatterLoader)
            except yaml.scanner.ScannerError as exc:
                # Older BearCode generated plain strings without escaping colons.
                # Only recover a flat legacy header; malformed structured YAML is reported.
                if exc.problem != "mapping values are not allowed here":
                    raise ValueError("Invalid YAML frontmatter.") from exc
                legacy = {}
                for legacy_line in header.splitlines():
                    if not legacy_line.strip() or legacy_line.startswith("#"):
                        continue
                    match = _LEGACY_LINE.fullmatch(legacy_line)
                    if not match or match[2].startswith(("|", ">", "{")) or match[1] in legacy:
                        raise ValueError("Invalid YAML frontmatter.") from exc
                    legacy[match[1]] = match[2]
                meta = legacy
            except (RecursionError, yaml.YAMLError) as exc:
                raise ValueError("Invalid YAML frontmatter.") from exc
            if meta is None:
                meta = {}
            if not isinstance(meta, dict):
                raise ValueError("Frontmatter must be a YAML mapping.")
            return FrontmatterResult(meta=meta, body="".join(lines[idx + 1:]))
    raise ValueError("Markdown frontmatter has no closing '---'.")


def read_frontmatter_header(path: Path) -> dict[str, Any]:
    """Read only a bounded header, including its delimiters."""
    with path.open("rb") as handle:
        first = handle.readline(MAX_HEADER_BYTES + 1)
        if first.decode("utf-8-sig", errors="replace").rstrip() != "---":
            return {}
        header = bytearray(first)
        while len(header) < MAX_HEADER_BYTES:
            line = handle.readline(MAX_HEADER_BYTES - len(header) + 1)
            if not line:
                break
            header.extend(line)
            if len(header) <= MAX_HEADER_BYTES and line.rstrip() == b"---":
                return parse_frontmatter(header.decode("utf-8-sig")).meta
    raise ValueError("Markdown frontmatter is too large or has no closing '---'.")


def format_frontmatter(meta: dict[str, Any], body: str) -> str:
    header = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False)
    return f"---\n{header}---\n{body}"
