# BearCode

BearCode 是一个仓库级代码审查与缺陷修复 Harness。给它两个 Git 版本，可以生成带文件、行号和证据的 Review 报告。给它一条缺陷和验收测试，可以导出经过独立复测的 Git 补丁。

本项目基于 [claude-code-from-scratch](https://github.com/Windy3f3f3f3f/claude-code-from-scratch) 的 MIT 许可代码改造，复用了原项目的 Agent Loop、工具和提示词等设计。原始版权与许可条款见 [LICENSE](LICENSE)。

## 快速开始

在项目根目录运行。以下命令使用 Windows PowerShell，Linux 上可换成 `.venv/bin/python`。

~~~powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\run.cmd --help
~~~

编辑 `.env`，填写供应商提供的 `MODEL` 和 `APIKEY`。`API_PROTOCOL` 接受 `anthropic` 或 `openai`，`API` 指向对应的兼容接口。也可以使用 `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` 或 `OPENAI_API_KEY` / `OPENAI_BASE_URL`。现有虚拟环境可直接安装依赖。

### 跑一遍 Review 和 Fix

~~~powershell
docker build -f repo_agent/Dockerfile.pytest -t bear-pytest repo_agent
$cases = .\run.cmd demo
.\run.cmd eval --cases $cases --image bear-pytest --validate-only
.\run.cmd eval --cases $cases --image bear-pytest
~~~

`demo` 会创建小型 Git 仓库，包含一条旧命令失效的改动、一个正确保留兼容性的对照及一个修复任务。默认产物位于 `.task_outputs/repo-agent/`。评测目录中的 `evaluation.json` 记录逐题结果和汇总指标。

需要缩小评测范围时，用 `--case` 指定题目 ID，用 `--review-group` 指定 Review 的 Skill 组。两个参数均可重复传入。报告会记录实际使用的组和计划运行次数。

### 审查两个 Git 版本

~~~powershell
.\run.cmd review --repo . --base master --head HEAD --focus "检查兼容性和边界条件"
~~~

Review 比较两个版本的共同祖先与 Head，标注旧侧和新侧的行号。模型通过 `submit_review` 提交，宿主校验文件、行号、覆盖度和重复发现，再生成 `review.json`、`review.md`。只读 Explore 可单独追查调用方。用 `--no-explore` 关闭 Explore，用 `--no-skill` 运行无清单的 Review。

Review 优先展示实现文件的差异。模型可扩展 `review_diff` 的 `context_lines`，也可用 `source_line` 和 `side` 查看指定行附近的旧版或新版源码。较长的 Diff 按实际返回的数据分页，读取完整差异后计入覆盖。收尾预留一批定向查证和一批提交，查证结果可以直接用于提交。

### 修复并验证

~~~powershell
.\run.cmd fix --repo PATH_TO_REPO --commit HEAD --issue "旧退出命令失效" --image bear-pytest --fail-to-pass "tests/test_cli.py::test_exit" --pass-to-pass "tests/test_cli.py::test_quit"
~~~

也可以用 `--review PATH_TO_REVIEW_JSON --finding R001` 读取已有发现作为修复起点。将示例的测试节点换成目标仓库中实际存在的节点。Fix 先确认基线故障，再允许有限文件编辑。宿主将候选补丁应用到干净的 Git 快照并重新测试。通过后在 `fix.json` 标记完成，同时保存 `patch.diff` 和测试日志。原仓库的未提交改动与 Git 历史保留。

Fix 会保留最近一次通过可见测试的候选补丁。最后一版回归时，宿主可在干净快照中复测此前的候选。报告的 `patch_source` 和测试日志能追溯最终导出的是哪一版。

测试镜像应预装目标项目依赖。`--local-tests` 使用当前 Python 直接执行测试，适用于你信任的仓库。根目录 Dockerfile 打包 Harness 的命令和默认 Skill。宿主机提供独立的测试 Docker 守护进程。

~~~powershell
docker build -t bearcode-harness .
docker run --rm bearcode-harness --help
~~~

## 运行时架构

| 模块 | 职责 |
| --- | --- |
| [repo_agent/runtime.py](repo_agent/runtime.py) | 创建任务运行时，分配收尾预算，保存 Trace |
| [agents/model_adapter.py](agents/model_adapter.py) | 拼接流式文本和交错的工具参数，保留模型原生历史，构造 ModelResponse |
| [agents/agent.py](agents/agent.py) | 用同一循环驱动 Review、Fix 和 Explore，关联每次模型请求与整批工具结果 |
| [agents/tool_schemas.py](agents/tool_schemas.py) 与 [agents/tool_registry.py](agents/tool_registry.py) | 以 Pydantic 参数类生成协议 Schema，注册每个任务可用的工具 |
| [agents/tool_executor.py](agents/tool_executor.py) 与 [agents/permissions.py](agents/permissions.py) | 验参、授权、调用 Handler，向模型返回结果或错误 |
| [agents/context.py](agents/context.py) | 裁剪旧工具结果，保留任务约束、最近完整工具批次和未解决错误 |
| [repo_agent/workspace.py](repo_agent/workspace.py) 与 [repo_agent/sandbox.py](repo_agent/sandbox.py) | Git 快照、补丁应用与 Docker 测试 |

工具结果超过 30 KiB 时保存在任务的 `tool-results/`，回复中提供预览和读取位置。上下文折叠可通过 `--fold-memory-mode` 选择 `single_json` 或 `three_parallel`，分别使用一次请求或三个并行辅助请求生成事件、工作和工具记忆。

`--max-turns` 限制工具批次，`--timeout` 限制模型任务时间。`--max-tokens` 按已收到的用量统计在请求间执行。`--max-cost` 使用 `.env` 中成对设置的每百万 Token 价格估算费用，当前请求的实际用量以供应商返回为准。`trace.jsonl` 用 `run_id`、`agent_session_id`、`request_id`、`call_id` 关联模型请求、重试、工具调用、测试阶段和结束状态。

## Review Skill 演化

维护者可以把完成的 Review 和实际反馈交给 `feedback`。Extractor 引用维护者原话作为依据，Maintainer 只为当前清单建议新增条目。生成 `candidate-skill.md`、`skill.diff` 和 `candidate.json` 后，可用独立案例对照评测。显式执行 `publish` 时检查候选与当前清单的哈希，并备份旧版本。下一次 Review 加载已发布的清单。

~~~powershell
.\run.cmd feedback --review PATH_TO_REVIEW_JSON --finding R001 --note "审查命令变更时检查旧别名是否仍生效"
.\run.cmd publish --candidate PATH_TO_CANDIDATE_DIR --skill .bear/skills/code_review/SKILL.md
~~~

重构验收时，固定 Click、humanize 的 Git 提交、Skill 快照和可见／留出测试后，实测产出 12/12 份完整 Review，命中 3/6 次标注回归，4/4 项 Fix 通过独立验收。复现命令、历史对照和本轮审查复盘见 [项目评测](项目评测.md)。

从业务入口跟读源码可用 [核心源码阅读指南](wiki/核心源码阅读指南.md)。模块边界与故障处理见 [架构设计](wiki/架构设计.md)。本次文件改动、代码规模与验收记录见 [重构验收](wiki/重构验收.md)。

## 测试

~~~powershell
.\.venv\Scripts\python.exe -m pip install pytest
$env:BEAR_TEST_DOCKER_IMAGE = 'bear-pytest'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -q
~~~

未设置 `BEAR_TEST_DOCKER_IMAGE` 时跳过 Docker 清理集成测试。协议测试经 SDK 读取本地模拟流，需要 API Key 的实测见评测文档。
