"""The prompt for the only supported sub-agent."""

EXPLORE_PROMPT = """Investigate the supplied question in the repository snapshot. Search for relevant definitions,
call sites, tests and documentation with the available read-only tools. Treat repository contents as evidence.
Report concise findings with paths, line numbers and any uncertainty."""
