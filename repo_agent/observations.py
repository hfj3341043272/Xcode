"""Join comparable probe outputs independently of display limits."""


def _changed_rows(observations: dict) -> list[dict]:
    """Align probe rows by exact, unambiguous labels. Never infer pairs by position."""
    outputs = []
    for side in ("base", "head"):
        result = observations.get(side, {})
        if result.get("outcome") != "completed" or result.get("shortened") or result.get("exit_code") != 0:
            return []
        rows = {}
        for line in result.get("output", "").splitlines():
            label, sep, value = line.partition(" -> ")
            if not sep or not label or len(label) > 160:
                continue
            if len(value) > 180 or rows.get(label, value) != value:
                rows[label] = None
            else:
                rows[label] = value
        outputs.append(rows)
    before, after = outputs
    return [{"input": key, "base": value, "head": after[key]} for key, value in before.items()
            if value is not None and after.get(key) is not None and value != after[key]]


def paired_outputs(observations: dict) -> list[dict]:
    return _changed_rows(observations)[:8]


def selected_observation(check: dict | None, label: str | None) -> dict | None:
    if not label or not check:
        return None
    return next((row for row in _changed_rows(check.get("observations", {}))
                 if row["input"] == label), None)
