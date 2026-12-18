"""Join comparable probe outputs independently of display limits."""
import re

_ABSENT_API = re.compile(r"(?m)^((?:ImportError|AttributeError):[^\n]{1,160})")


def _parse_rows(output: str) -> dict[str, str | None]:
    rows: dict[str, str | None] = {}
    for line in output.splitlines():
        label, sep, value = line.partition(" -> ")
        if not sep or not label or len(label) > 160:
            continue
        if len(value) > 180 or rows.get(label, value) != value:
            rows[label] = None
        else:
            rows[label] = value
    return rows


def _changed_rows(observations: dict) -> list[dict]:
    """Align probe rows by exact, unambiguous labels. Never infer pairs by position."""
    base = observations.get("base", {})
    head = observations.get("head", {})
    if any(side.get("outcome") != "completed" or side.get("shortened") for side in (base, head)):
        return []
    if head.get("exit_code") != 0:
        return []
    after = _parse_rows(head.get("output", ""))
    if base.get("exit_code") == 0:
        before = _parse_rows(base.get("output", ""))
        return [{"input": key, "base": value, "head": after[key]} for key, value in before.items()
                if value is not None and after.get(key) is not None and value != after[key]]
    # A probe importing a newly added API fails on base with ImportError/AttributeError while head succeeds.
    if match := _ABSENT_API.search(base.get("output", "")):
        base_summary = match.group(1).strip()
        return [{"input": key, "base": base_summary, "head": value} for key, value in after.items()
                if value is not None and value != base_summary]
    return []


def paired_outputs(observations: dict) -> list[dict]:
    return _changed_rows(observations)[:8]


def selected_observation(check: dict | None, label: str | None) -> dict | None:
    if not label or not check:
        return None
    return next((row for row in _changed_rows(check.get("observations", {}))
                 if row["input"] == label), None)
