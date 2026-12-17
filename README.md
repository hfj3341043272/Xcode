# BearCode

BearCode 是一个仓库级代码审查（Review）与缺陷修复（Fix）Agent Harness：给定两个 Git 版本，生成带文件、行号和双版本行为探针实证的 Review 报告；给定缺陷与验收测试，在隔离 Docker 沙箱中导出经过独立复测（F2P / P2P / 隐藏测试）的 Git 补丁。

本项目基于 [claude-code-from-scratch](https://github.com/Windy3f3f3f3f/claude-code-from-scratch) 的 MIT 许可运行时改造，复用了基础 Agent Loop、工具执行与提示词框架，在此之上构建了 **仓库级 Review/Fix 工作流、双版本 Docker 行为探针、预算与收尾控制、全链路 Trace/Snapshot 追踪及离线/在线评测体系**。原始版权与许可条款见 [LICENSE](LICENSE)。

## 系统架构

```mermaid
flowchart LR
    CLI["CLI / Eval Runner<br/>repo_agent"] --> RT["Task Runtime & Budget<br/>runtime.py / agent.py"]
    RT --> LLM["Model Adapter<br/>Anthropic / OpenAI"]
    RT --> TOOLS["Read / Diff / AST Investigation<br/>review.py / investigation.py"]
    RT --> SANDBOX["Docker Isolated Sandbox<br/>compare_behavior / pytest"]
    TOOLS --> VERIFY["Submission & Evidence Gate<br/>citations / changed_rows"]
    SANDBOX --> VERIFY
    VERIFY --> OUT["Artifacts & Trace<br/>review.json / patch.diff / trace.jsonl"]
```

## 实测结果（Review 未见集 + Fix 正式基准）

### 1. Fix 正式基准（`formal.json`，12 题：Click / humanize / more-itertools）

在干净 Docker 快照中独立验收可见 `FAIL_TO_PASS`、`PASS_TO_PASS` 及**独立隐藏测试**（DeepSeek Flash `--thinking`）：

| 迭代阶段 | 关键改动 | 修复率 | `FAIL_TO_PASS` | `PASS_TO_PASS` | 独立隐藏测试 | 耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 初始版本 | 无 `read_file` 默认分页，单题 250k 预算 | 10 / 12（83.3%） | 11 / 13 | 136 / 152 | 21 / 25 | 753.9s |
| **最终版本** | **`fix.py` 增加 120 行默认分页保护 + 450k 缓存预算** | **12 / 12（100.0%）** | **13 / 13** | **152 / 152** | **25 / 25** | **690.5s** |

- 修复前未解决的 2 题均为 `src/click/core.py`（3000 行）大文件读取触发缓存 Token 上限；增加默认分页后 12 题全部在干净快照中通过全部 **190 / 190** 测试实例（含 25 个隐藏测试，零过拟合），且总耗时更短。

### 2. Review 未见集（`skill-validation.json` 7 题 + `skill-holdout.json` 4 题，合计 11 题：7 缺陷 + 4 对照）

与开发集 Git Head 完全分离，基线 Skill 冻结，开启 Docker `compare_behavior` 探针，并用**异构模型 `MiniMax-M4`** 做独立 Judge（消除同模型偏差）：

| 评测范围与阶段 | 配置 | 完成率 | 提交失败 | Gold Recall | 异构 Judge Precision | 对照题误报 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 未见 11 题（优化前基线） | DeepSeek Flash（关 thinking）+ 原 Harness | 10 / 11（90.9%） | 4 次 | 3 / 7（42.9%） | — | 0 / 4 |
| 未见 `validation` 7 题（优化后对照） | DeepSeek Flash（`--thinking`）+ 最终 Harness | **7 / 7（100.0%）** | **0 次** | 3 / 5（60.0%） | **100.0%（9/9）** | **0 / 2** |
| 未见 `holdout` 4 题（留出终验） | DeepSeek Flash（`--thinking`）+ 最终 Harness | **4 / 4（100.0%）** | **0 次** | **2 / 2（100.0%）** | **100.0%（3/3）** | **0 / 2** |
| **未见 11 题最终合计** | **DeepSeek Flash（`--thinking`）+ 最终 Harness** | **11 / 11（100.0%）** | **0 次** | **5 / 7（71.4%）** | **100.0%（12/12）** | **0 / 4** |

- **Harness 修复项**：通过逐题 Trace/Snapshot 归因，修复了新增 API 在 base 侧 `ImportError` 导致 `changed_rows` 为空、探针配额过低（2 → 4）、Docker 镜像缺少历史依赖 `six`、`submit_review` 对自然语言 `behavior` 精确等值误杀、同根因重复拆条，以及 DeepSeek `--thinking` 模式下收尾提交流式 JSON 截断问题。
- **局限说明**：上述结果为单次运行统计，且小样本下每题对百分比影响较大；异构 Judge（`MiniMax-M4`）覆盖率 100%，12 条 Finding 全部判定为 `correct`（含 7 条 Gold 之外经代码/探针证实的额外真缺陷），0 `duplicate`、0 `incorrect`。完整历史实验与复现命令见 [项目评测](docs/experiments/项目评测.md)。

## 快速开始

在项目根目录运行。以下命令使用 Windows PowerShell，Linux 上可换成 `.venv/bin/python`。

~~~powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\run.cmd
~~~

编辑 `.env`，填写供应商提供的 `MODEL` 和 `APIKEY`。`API_PROTOCOL` 接受 `anthropic` 或 `openai`，`API` 指向对应的兼容接口。也可以使用 `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` 或 `OPENAI_API_KEY` / `OPENAI_BASE_URL`。现有虚拟环境可直接安装依赖。

进入终端后，在 `BearCode ❯` 处输入 `1` 审查改动、`2` 修复缺陷、`3` 做单题评测或 `4` 生成本地示例。任务结束会显示报告或补丁路径并返回菜单输入。用 `/help` 重新显示菜单，用 `0` 或 `exit` 退出。

只想熟悉界面时，选 `4` 生成示例。示例生成只使用本地 Git。随后选 `3` 可从生成的清单中选一题调用模型。Linux 上用 `python -m repo_agent` 打开同一界面。用 `.\run.cmd --help` 查看适合脚本调用的子命令。

### 用本地示例跑一遍 Review 和 Fix

~~~powershell
docker build -f repo_agent/Dockerfile.pytest -t bear-pytest repo_agent
$cases = .\run.cmd demo
.\run.cmd eval --cases $cases --image bear-pytest --validate-only
.\run.cmd eval --cases $cases --image bear-pytest
~~~

`demo` 会创建小型 Git 仓库，包含一条旧命令失效的改动、一个兼容性对照及一个修复任务。默认产物位于 `.task_outputs/repo-agent/`，打开其中的 `summary.md` 可以找到逐题报告和日志。

### 审查两个 Git 版本

~~~powershell
.\run.cmd review --repo . --base master --head HEAD --focus "检查兼容性和边界条件"
~~~

Review 比较两个版本的共同祖先与 Head，标注旧侧和新侧的行号。模型通过 `submit_review` 提交，宿主校验文件、行号、覆盖度和重复发现，再生成 `review.json`、`review.md`。只读 Explore 可单独追查调用方。用 `--no-explore` 关闭 Explore，用 `--no-skill` 运行无清单的 Review。

Review 优先展示实现文件的差异，并保留重命名文件的新旧路径。模型可用 `review_diff` 的 `source_line` 和 `side` 查看旧版或新版源码。加 `definition` 会读取所在的 Python 函数或类，加 `callers` 会返回待核对的调用位置。报告的 `context_assessment` 记录已返回的源码、实际读取过的调用方和证据缺口。较长的 Diff 按实际返回的数据分页。提交失败时可用剩余批次按校验反馈修正。

审查和评测都可以用 `--review-image bear-pytest` 开启 `compare_behavior`。镜像须在本地准备好，并包含示例所需的 Python 依赖。工具接受一段 Python 示例或一个已有 pytest 测试节点，用只读、禁网的 Git 快照对比两版结果。`review.json` 的 `behavior_checks` 保存结果，Finding 可通过 `behavior_check` 引用。

单次 Review 默认用独立验证器复核候选发现。它最多使用一次附加模型请求，记录确认、拒绝、重复或证据不足。待核实的候选保存在 `unconfirmed_findings`，证据不足的报告记为 `partial`。Fix 可以通过已确认的发现接收触发条件、相关源码位置和复现结果。`eval --verify-findings` 会为选中的所有组使用相同的验证机制。

`trace.jsonl` 的 `tool_evidence` 记录 Diff 页、读取的源码行、旧版／新版及搜索命中位置。长结果使用 `preview` 标记，区分完整返回与预览。Review 的取证复核使用当前未读差异和最近被拒绝的锚点，已覆盖且无待修正锚点时可以直接进入提交阶段。`behavior` 保存触发输入与旧／新行为，宿主检查的是证据位置、结构和覆盖。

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
| [repo_agent/investigation.py](repo_agent/investigation.py) 与 [repo_agent/finding_verifier.py](repo_agent/finding_verifier.py) | Python 定义与调用候选检索、逐条复核 Finding |
| [repo_agent/workspace.py](repo_agent/workspace.py) 与 [repo_agent/sandbox.py](repo_agent/sandbox.py) | Git 快照、补丁应用与 Docker 测试 |

工具结果超过 30 KiB 时保存在任务的 `tool-results/`，回复中提供预览和读取位置。上下文折叠可通过 `--fold-memory-mode` 选择 `single_json` 或 `three_parallel`，分别使用一次请求或三个并行辅助请求生成事件、工作和工具记忆。

`--max-turns` 限制工具批次，`--max-tools` 限制单题实际调用的工具数，`--timeout` 限制模型任务时间。`--max-tokens` 和 `--max-cost` 根据供应商已返回的用量在请求间检查。评测可用 `--total-requests` 限制整轮模型请求次数，包括复核和重试。`--total-tokens` 在整轮已计量用量达到阈值后停发新请求。`trace.jsonl` 用 `run_id`、`agent_session_id`、`request_id`、`call_id` 关联模型请求、重试、工具调用、测试阶段和结束状态。

## Review Skill 演化

维护者可以把 Review 报告和确认过的反馈交给 `feedback`。漏报可填改动文件与行号，也可从开发评测里选出漏掉的标注。误报与纠正关联已有 `--finding`，通用建议使用默认的 `reusable_guidance`。反馈记录包括维护者原话、旧版／新版证据、已返回的取证范围与超时信息。`--expected-behavior` 和 `--observed-behavior` 可分别记录正确行为与实际表现。

~~~powershell
$candidate = .\run.cmd feedback --review PATH_TO_REVIEW_JSON --type missed_defect --path commands.py --line 2 --note "旧退出命令原先可用，改动后被遗漏"
~~~

完成开发评测后，可用 `feedback --evaluation DEVELOPMENT_RUN_DIR --case CASE_ID --group baseline --type missed_defect --expected-index 0 --note "..."` 引用已确认漏掉的标注。Extractor 提取触发条件、检查动作、验证步骤及可能根因。Generalizer 规整候选的适用范围、证据要求和排除条件。Maintainer 可新增、修订、合并、废弃规则，或记录需人工判断的冲突。

候选目录包含 `feedback.json`、`candidate-skill.md`、`skill.diff` 和 `candidate.json`。用 `skill-rules` 查看规则 ID。用 `--rule` 提交人工规则，搭配 `--refine RULE_ID` 修订、重复传入 `--merge RULE_ID` 合并，或用 `--retire RULE_ID` 废弃。修订和合并保留目标规则 ID。Review 加载核心清单及命中任务范围的专项规则，报告和 `usage.jsonl` 保存加载原因和 Finding 引用。

评测会汇总每条专项规则的加载、引用、匹配、未匹配和独立复核结果。规则的提示词开销按文本长度估计，供应商返回的用量记录在整次任务里。维护者可直接记录确认结论，反馈会关联当时的 Skill 哈希和规则 ID。

~~~powershell
.\run.cmd feedback --review PATH_TO_REVIEW_JSON --type confirmed_finding --finding R001 --note "已复核，旧退出命令在这个提交被移除"
~~~

三份清单都只包含 Review 题。开发集 6 题用于诊断和提取规则，验证集 7 题用于候选检查，留出集 4 题用于最终验收。集合的 Git Head 分离。可先传 `--case` 做定向评测，再准备发布所需的完整对照。

~~~powershell
.\run.cmd eval --cases repo_agent/benchmarks/skill-development.json --review-group baseline --review-group evolved --verify-findings --review-image bear-pytest --evolved-skill (Join-Path $candidate 'candidate-skill.md')
.\run.cmd eval --cases repo_agent/benchmarks/skill-validation.json --review-group baseline --review-group evolved --verify-findings --review-image bear-pytest --evolved-skill (Join-Path $candidate 'candidate-skill.md')
.\run.cmd eval --cases repo_agent/benchmarks/skill-holdout.json --review-group baseline --review-group evolved --verify-findings --review-image bear-pytest --evolved-skill (Join-Path $candidate 'candidate-skill.md')
~~~

把评测输出目录交给 `publish`。标有 `validation` 的评测需要配对的 `holdout` 结果，两轮都运行完整清单。发布检查冻结输入和哈希、逐题完整性、开发目标改善、验证与留出集的关键命中及干净案例误报。使用 `--check` 可生成 `assessment.json` 供人工确认。人工发布会写入 `publication.json`。发布与回滚都会备份当前版本，备份文件名包含版本哈希的前 12 位。

~~~powershell
.\run.cmd publish --candidate $candidate --skill .bear/skills/code_review/SKILL.md --development DEVELOPMENT_RUN_DIR --validation VALIDATION_RUN_DIR --holdout HOLDOUT_RUN_DIR --check
.\run.cmd rollback-skill --skill .bear/skills/code_review/SKILL.md --to BACKUP_HASH
~~~

从业务入口跟读源码可用 [核心源码阅读指南](wiki/核心源码阅读指南.md)。模块边界与故障处理见 [架构设计](wiki/架构设计.md)。本次文件改动、代码规模与验收记录见 [重构验收](wiki/重构验收.md)。

## 正式评测

正式清单固定 Click、humanize、more-itertools 的 8 项 Review 和 12 项 Fix。默认每题只跑一次。Review 使用同一份冻结 Skill，Verifier 默认为关闭，评分使用 Gold 匹配及独立 Judge。Fix 用 Docker 复测最终补丁的可见 `FAIL_TO_PASS`、`PASS_TO_PASS` 及隐藏测试。获取三份上游仓库和构建镜像的命令见 [项目评测](docs/experiments/项目评测.md)。

~~~powershell
.\run.cmd eval --cases repo_agent/benchmarks/formal.json --image bear-pytest --validate-only
.\run.cmd eval --cases repo_agent/benchmarks/formal.json --image bear-pytest --case click-stdin-iterator --total-tokens TOKEN_BUDGET
.\run.cmd eval --cases repo_agent/benchmarks/formal.json --image bear-pytest --total-tokens TOKEN_BUDGET
.\run.cmd judge EVALUATION_DIRECTORY --model JUDGE_MODEL --max-tokens JUDGE_BUDGET
.\run.cmd resume EVALUATION_DIRECTORY
~~~

`--validate-only` 校验 Git 锚点、Review 双版本行为和 Fix 原始／参考版本，适合在配置模型前运行。模型执行时将 `TOKEN_BUDGET`、`JUDGE_BUDGET` 填为已确认的整数预算，`JUDGE_MODEL` 填独立评分所用的模型名。`summary.md` 汇总实际成绩，`evaluation.json` 记录冻结配置和逐题状态，`judge.json` 保留每条 Finding 的裁判结论与理由。评测与独立评分分别输出新目录。

## 测试

### 自动准备修复验收

Review 可以独立运行。需要修复时，从报告中选定 Finding，再让 Fix 在 Docker 中搜索已有 pytest，必要时生成一个复现用例。

~~~powershell
.\run.cmd review --repo REPO --base BASE --head HEAD --review-image bear-pytest
.\run.cmd fix --review REVIEW_JSON --finding R001 --image bear-pytest --auto-tests
~~~

已有正常版本的 Issue 可传入 `--base`。需要明确业务预期时，用 `--expected-behavior` 记录经开发者确认的接口契约。TestPlan 要求一个能复现缺陷的测试和至少一个已在缺陷版本通过的相关测试。冻结后的节点、基线和生成补丁存放在 `test-plan.json` 对应的运行目录。没有足够证据时返回 `needs_confirmation`。

### 离线评分准备与请求快照

`judge --prepare-only` 读取已有报告并准备证据包，无需配置模型。历史报告也可以使用这一入口重算 Gold 匹配。

~~~powershell
.\run.cmd judge EVALUATION_DIRECTORY --prepare-only
~~~

`review`、`fix`、`eval` 加 `--record-snapshots` 可保存每次主模型和辅助请求的逻辑输入与输出。按 `request_id` 连接 `snapshots/` 和 `trace.jsonl`，可以检查模型看到的源码、Skill、工具和预算。快照默认关闭，启用后会脱敏并写入任务目录。

### 本地回归

~~~powershell
.\.venv\Scripts\python.exe -m pip install pytest
$env:BEAR_TEST_DOCKER_IMAGE = 'bear-pytest'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -q
~~~

`BEAR_TEST_DOCKER_IMAGE` 用于启用沙箱清理和正式 Fix 隔离验收的 Docker 集成测试。真实模型测量使用正式评测命令。
