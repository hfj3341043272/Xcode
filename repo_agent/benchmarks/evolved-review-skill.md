---
name: code_review
description: Review code for bugs, security issues, regressions, maintainability risks,
  and missing tests.
user-invocable: false
when-to-use: 审查涉及公共命令、别名、接口输入集合或默认值的增删改，尤其可能影响既有用户行为的变更。
version: 0.1.1
last-evolved: '2026-12-08T02:19:23Z'
evolution-count: '1'
tags:
- code-review
- backward-compatibility
- cli-commands
- aliases
- regression
---

# Code Review Skill

Use this skill when reviewing source code, diffs, or implementation changes.

## Review Focus

Prioritize concrete findings over summaries. Focus on issues that can cause incorrect behavior, security exposure, regressions, data loss, resource leaks, or meaningful maintainability problems.

Check for:

- Correctness bugs and edge cases
- Security vulnerabilities, including injection, unsafe file paths, leaked secrets, and untrusted input handling
- Async, concurrency, lifecycle, and cancellation issues
- Error handling gaps and resource leaks
- API contract mismatches, invalid payload formats, and incompatible parameter names
- Missing or weak tests for changed behavior
- Maintainability risks that are likely to create future defects

## Review Method

Read the relevant files before making claims. If the user provides a file path, review that file directly. If the user provides a diff or describes a change, focus on the changed behavior and affected call sites.

Do not list generic best practices unless they apply to the code being reviewed. If there are no clear issues, say so and mention any remaining test gaps or residual risk.

## Output Format

Put findings first, ordered by severity. Include file and line references when possible.

Use this structure:

1. Findings
   - Severity
   - Location
   - Problem
   - Why it matters
   - Suggested fix
2. Open questions or assumptions
3. Test gaps or residual risk

If no issues are found, write: "No blocking issues found." Then list any test gaps or residual risk.

## Additional guidance from merge

- 审查公共命令、别名、接口输入集合或默认值的增删改时，先明确列出被删除或替换的既有输入。
- 核对该项目文档（如 README）中关于兼容性的明确承诺，确认变更是否违背。
- 检索现有调用方与测试，确认哪些依赖被删除的旧输入。
- 用旧输入和新输入各举一个具体例子，判断变更是否向后不兼容。
- 若存在兼容性破坏，标注高严重度并建议以增量方式新增（保留旧输入），同时补充缺失的测试与文档。

## Evolution Notes

- 2026-12-08: 以后审查公共命令或别名的增删时，请列出删除的既有输入，核对文档承诺和现有调用方，再用旧输入和新输入各举一个例子检查兼容性。把这一做法保存到代码审查清单。 Reason: 候选新增了针对公共命令、别名或输入集合删除的向后兼容性审查步骤，与 code_review 的回归检查职责一致，可作为具体检查规则合并。
