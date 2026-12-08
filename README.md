# Bear Agent

## 来源与许可

本项目的基础 Agent Runtime 参考并复用了 [claude-code-from-scratch](https://github.com/Windy3f3f3f3f/claude-code-from-scratch) 的实现，包括工具、提示词、Memory、MCP 和子 Agent 等模块。上游代码采用 MIT 许可，原作者版权与完整许可文本见仓库根目录 [LICENSE](LICENSE)。BearCode 在此基础上进行了修改和扩展。

Bear Agent 是一个基于 Python 实现的通用 **Agent Runtime**。它不是简单的命令行聊天工具，而是一个可运行、可阅读、可扩展的本地 runtime：统一编排模型推理、工具调用、权限控制、长期记忆、Skills、自进化、MCP 外部工具、子 Agent 和会话恢复。

项目重点是 **Harness**。模型只负责推理和提出工具调用意图，真正的环境操作由 Runtime 统一做权限判断、工具执行、结果回写、上下文压缩和经验沉淀。它适合学习通用 Agent 的底层机制，也适合作为个人 Agent、项目分析助手或领域 Agent 的二次开发基础。

## 核心亮点

- **通用 Agent Runtime**：统一编排模型、工具、权限、上下文、Memory、Skills 和外部扩展。
- **完整 Agent Loop**：模型请求、tool call 解析、权限检查、工具执行、tool result 回写、继续推理、会话保存形成闭环。
- **OpenAI / Anthropic 双协议**：支持 OpenAI-compatible 和 Anthropic-compatible 接口。
- **工具系统与权限控制**：支持读写文件、精确编辑、搜索、Shell、Skill 调用、子 Agent 和 MCP 工具；Plan Mode 下阻断写操作和 Shell。
- **Skills 体系**：通过项目级和用户级 `SKILL.md` 保存可复用方法，支持检索、调用、inline / fork 执行和版本化演化。
- **长期 Memory**：通过 `.bear/project-id` 关联项目记忆，保留此文件后，移动项目目录仍可找到原有记忆。
- **Skills 自进化**：从用户反馈中自动抽取可复用规则，新增或合并到 `SKILL.md`。
- **MCP 外部工具扩展**：基于上游实现的 stdio JSON-RPC MCP Client，把外部 MCP Server 工具包装为 `mcp__server__tool`。
- **子 Agent**：支持 `explore`、`plan`、`general` 以及自定义子 Agent。
- **会话树与上下文压缩**支持逐轮持久化、历史恢复、fork 分支和 `/compact`，使用 SQLite 保存节点与上下文快照。

## 项目架构

![Bear Agent 总体架构](wiki/assets/architecture/01-overall-architecture.svg)

核心运行链路：

```text
用户输入
  -> agents/main.py
  -> Agent.chat()
  -> 构建 Prompt / 检索 Skills / 预取 Memory / 初始化 MCP
  -> 调用 OpenAI-compatible 或 Anthropic-compatible 模型
  -> 模型返回文本或 tool call
  -> Runtime 做权限检查
  -> 执行工具 / Skill / MCP / 子 Agent
  -> tool result 回写模型
  -> 保存 Session
  -> 后台执行 Skill usage tracking 和 online skill evolution
```

## 目录结构

```text
BearCode/
├── agents/
│   ├── main.py                    # CLI 入口、REPL、参数解析
│   ├── agent.py                   # Agent Runtime、模型调用、工具调度、上下文压缩
│   ├── tools.py                   # 内置工具和权限系统
│   ├── prompt.py                  # System prompt 动态构建
│   ├── skills.py                  # Skills 加载、检索、执行、创建和演化封装
│   ├── online_skill_evolution.py  # 在线 Skill 抽取和 add/merge/discard 决策
│   ├── skill_evolution.py         # Skill 落盘、版本快照、审计统计
│   ├── memory.py                  # 长期记忆系统
│   ├── mcp_client.py              # MCP stdio JSON-RPC 客户端
│   ├── subagent.py                # 子 Agent 配置
│   ├── session.py                 # 会话入口与旧 JSON 兼容
│   ├── session_tree.py            # SQLite 会话节点、快照与分支
│   └── ui.py                      # 终端 UI 输出
├── .bear/
│   ├── skills/                    # 项目级 Skills
│   └── skill-evolution/           # Skills 自进化审计产物
├── wiki/                          # 项目文档中心
├── Dockerfile
├── requirements.txt
└── README.md
```

## 快速启动

### 1. 准备环境

需要 Python 3.11 或更高版本，以及一个 OpenAI 或 Anthropic 兼容的模型接口。Windows PowerShell 中安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux 中安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置 `.env`

首次配置时，可复制项目根目录的 `.env.example` 为 `.env`，填入自己的 API key。系统环境变量优先于此文件。以下是 DeepSeek 的 Anthropic 兼容配置：

```env
API_PROTOCOL=anthropic
API=https://api.deepseek.com/anthropic
MODEL=deepseek-flash
APIKEY=
```

OpenAI-compatible 示例：

```env
API_PROTOCOL=openai
OPENAI_API_KEY=
OPENAI_BASE_URL=https://your-host/v1
MODEL=gpt-4o
```

`--api-protocol`、`--api-base` 和 `--model` 可覆盖相应配置。DeepSeek 官方接口默认请求关闭思考，启动时加 `--thinking` 可开启。 [DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)

费用估算使用 `BEAR_INPUT_USD_PER_MILLION` 和 `BEAR_OUTPUT_USD_PER_MILLION` 两个费率。未配置费率时仅展示 token 用量。使用 `--max-cost` 时需同时设置两项。

### 3. 启动 REPL

Windows PowerShell：

```powershell
.\run.cmd
```

PyCharm 可用项目 `.venv` 作为解释器，工作目录选项目根目录，直接运行 `agents/main.py`。

macOS / Linux：

```bash
python3 -m agents.main
```

启动后直接输入任务，例如：

```text
阅读这个项目，告诉我 agent loop 是怎么跑起来的
```

在 `BearCode ❯` 提示符处输入 `exit` 并按回车，即可结束当前命令行会话。

### 4. 执行一次性任务

```bash
python3 -m agents.main "总结这个项目的目录结构和核心模块"
```

### 5. 使用 Plan Mode

Plan Mode 适合重构、复杂修复和多文件修改。它会先只读分析和写计划，用户审批后再执行。

```bash
python3 -m agents.main --plan "分析 Skills 检索逻辑应该如何优化"
```

REPL 中也可以输入：

```text
/plan
```

### 6. 会话树、恢复与分支

每次用户提问生成一个节点，其中保存本轮消息、工具调用记录和结束时的模型上下文快照。`/tree` 展示节点编号、完成状态、当前位置 `*` 和分支入口。一次手动 `/compact` 也会生成一个可恢复的快照节点。

在 PyCharm 运行程序后，先完成两三轮对话，再输入 `/tree`，复制想回到的节点编号即可操作。编号支持至少四位的唯一前缀，有歧义时使用更长的编号。

| 命令 | 操作 |
| --- | --- |
| `/sessions` | 列出当前项目、当前 API 协议下的会话与分支来源 |
| `/tree` | 查看当前会话的节点，`*` 标记当前选中的节点 |
| `/tree <会话ID>` | 查看另一个会话，首次选中旧 JSON 时自动导入 |
| `/history [节点ID] [会话ID]` | 查看从起点到所选节点的消息和工具记录，省略编号时使用当前节点，可指定另一个会话 |
| `/restore <节点ID> [会话ID]` | 加载该节点的对话上下文，下一次提问或手动压缩会创建新分支 |
| `/fork <节点ID> [会话ID]` | 立即复制起点至该节点的路径，创建并切换到新会话 |
| `/clear` | 开始一个空会话，下一次提问时保存新节点 |

例如，从第二轮重新讨论实现方式，可以先输入 `/restore 第二轮节点ID`，再输入“换一种实现方式”。新回复会记录到新会话中，`/sessions` 可以找到原会话和新分支。

`--resume` 选取当前项目、当前 API 协议下最近的可恢复会话，从最后一个完整节点创建新分支。`--resume <会话ID>` 可指定会话。Windows 下可运行 `.\run.cmd --resume`。

```bash
python3 -m agents.main --resume
```

恢复后直接执行一次提问时，用 `--` 分隔位置参数，例如 `python -m agents.main --resume -- "继续解释上一轮的方案"`。

会话数据库位于 `~/.bear-code/sessions/sessions.sqlite3`，主 Agent 的长工具结果默认归档到同目录下的 `artifacts/<会话ID>/`。数据库使用 WAL、外键和事务，分支复制会重新分配节点 ID 并连接父节点。不同分支可以引用已归档的同一份工具输出。

`completed` 节点可恢复或 fork。达到预算或输出被截断的节点标记为 `partial`，取消标记为 `interrupted`，异常标记为 `failed`。进程被强制关闭时，来不及收尾的节点会显示为 `running`，已写入的消息可以通过 `/history` 查看。重启后，用 `/sessions` 找到原会话，再用 `/tree 会话ID` 和 `/history 节点ID 会话ID` 查看未完成节点。启动恢复会选择该路径上最近的完整节点。

恢复会话后，Agent 使用选中轮次的上下文继续处理当前磁盘文件，并重新读取待编辑文件。文件版本回退需要配合 Git 或文件快照。工具授权使用当前启动配置。

旧版 `~/.bear-code/sessions/<会话ID>.json` 在首次选中时导入为一个 `import` 快照节点。逐轮历史从新功能启用后开始积累。已有压缩摘要可以导入，已经丢失的历史细节需要原始备份才能补回。每轮保存完整上下文快照会增加存储量。

可用 `--workspace DIR` 指定另一个项目。添加 `--trust-project` 会启用该目录的 `.env`、MCP 和项目权限配置。文件工具按工作区校验路径，写入已有文件前需要读取当前版本。获批的 Shell 命令仍使用本机用户权限。

旧版记忆会在原项目路径首次初始化时复制到按 ID 管理的目录。如果你先移动了项目，可在新目录启动时加 `--migrate-memory-from 旧目录`。

### 7. 折叠对照评测

BearCode 早期自行试跑折叠评测时，得到的数据偏低。因此，Wiki 中用于说明 GAIA / HLE 指标和记忆折叠消融的 `53.3%`、`20.2%`、`44.7%` **直接复用 [DeepAgent 论文](paper/deepAgents.pdf)的结果**，用于展示论文方法的量化参照。数据集和评测入口都在仓库中，想了解 BearCode 在自己配置下的表现，可以自行运行。

先校验案例，再运行同题的折叠开启/关闭对照。实际评测会调用模型，每个对照组使用独立的工作区。逐题答案、判分和轨迹保存在指定的输出目录。

```bash
python3 -m agents.eval_folding --cases data/folding_eval_smoke.jsonl --output .bear/folding-eval/smoke-001 --validate-only
python3 -m agents.eval_folding --cases data/folding_eval_smoke.jsonl --output .bear/folding-eval/smoke-001 --fold-after-turn 2
```

评测入口默认采用参考 DeepAgent 源码的三路并行记忆生成（事件、工作、工具）和每题最多 3 次折叠；可通过 `--fold-memory-mode single_json`、`--max-fold-limit N` 做本项目内部对照。`--fold-after-turn` 是 BearCode 为短样例增加的固定触发，不是论文原始触发方式。此入口的工具环境与判分器仍不同于论文，生成的分数不能直接对标论文表格。

样例仅用于确认评测链路；论文数字的出处、自行评测方式和结果口径见 [Wiki 评测部分](wiki/折叠评测部分.md)及 [项目评测.md](项目评测.md)。

### 8. 使用 Docker 启动

```bash
docker build -t bearcode .
docker run --rm -it --env-file .env bearcode
```

默认镜像包含 Python CLI。外部 MCP 服务需要 Node.js 和 Chromium 时，可用 `docker build --target browser -t bearcode-browser .` 构建对应镜像。

## Skills 自进化

Bear Agent 的核心特色是 **Skills 自进化**。它可以从用户明确反馈中抽取未来可复用的规则，并自动新增或合并到项目级或用户级 `SKILL.md`。

### 1. 开启自动自进化

默认 `BEAR_AUTO_SKILL_EVOLUTION` 是开启的。为了明确配置，建议在 `.env` 中写：

```env
BEAR_AUTO_SKILL_EVOLUTION=1
BEAR_AUTO_SKILL_TARGET=project
```

含义：

- `BEAR_AUTO_SKILL_EVOLUTION=1`：启用在线 Skill 自进化。
- `BEAR_AUTO_SKILL_TARGET=project`：自动新增和合并的范围为当前项目的 `.bear/skills/`。

如果希望沉淀为所有项目共享的个人 Skill：

```env
BEAR_AUTO_SKILL_TARGET=user
```

对应路径：

```text
project: <project>/.bear/skills/<skill_name>/SKILL.md
user:    ~/.bear/skills/<skill_name>/SKILL.md
```

### 2. 用允许写入的权限模式启动

后台自动写入 Skill 需要当前权限模式允许写文件。推荐使用：

```bash
BEAR_AUTO_SKILL_EVOLUTION=1 \
BEAR_AUTO_SKILL_TARGET=project \
python3 -m agents.main --accept-edits
```

也可以使用更激进的模式：

```bash
python3 -m agents.main --yolo
```

不建议长期默认使用 `--yolo`，因为它会跳过确认。日常推荐 `--accept-edits`。

### 3. 给出可复用反馈

自进化不是把每一句话都写成 Skill。它只适合沉淀稳定、明确、未来同类任务仍适用的规则。

不太适合沉淀：

```text
帮我写一篇 500 字政府报告。
```

适合沉淀：

```text
以后写政府报告、工作汇报、调研材料时，默认先给可直接使用的初稿，不要连续追问；结构按“标题、背景、主要情况、问题分析、工作举措、下一步计划”组织，语言要正式克制。
```

适合演化已有 Skill：

```text
以后这类政府报告还要加入关键数据指标，不能只写概念性表述。
```

### 4. 自进化链路如何工作

```text
第 N 轮用户任务
  -> Agent 输出结果
  -> 保存 pending extraction window
第 N+1 轮用户反馈
  -> 合并进上一轮 window
  -> online_ingest()
  -> Extractor 抽取候选 Skill
  -> Maintainer 判断 add / merge / discard
  -> create_skill_file() 或 evolve_skill_file()
  -> 写入 SKILL.md
  -> 记录 provenance、usage stats 和版本快照
```

核心文件：

```text
agents/agent.py
agents/online_skill_evolution.py
agents/skills.py
agents/skill_evolution.py
```

审计产物：

```text
.bear/skill-evolution/usage.jsonl
.bear/skill-evolution/online_provenance.jsonl
.bear/skill-evolution/online_skill_provenance.json
.bear/skill-evolution/skill_usage_stats.json
.bear/skill-evolution/history/
```

## 仓库代码审查与缺陷修复

`repo_agent` 使用当前 BearCode 的 `.env` 模型配置。Review 比较两个 Git 版本，激活固定版本的 `code_review` Skill，读取改动和相关调用方，在独立快照中输出 `review.json` 和 `review.md`。diff 显示新增和删除行对应的 Git 行号。无效发现会得到定位反馈，已通过校验的条目可保存在部分报告里。Review 为提交和纠错预留轮次，报告通过后结束模型循环。主 Agent 可以调用只读 Explore 子 Agent。

Review 和 Fix 复用底座的上下文折叠。执行期间保留最近一次完整工具批次和仍未解决的工具错误。每次模型请求、响应与工具调用可在 `trace.jsonl` 中通过 `request_id` 对应查询，响应记录耗时、Token 用量与停止原因。

```powershell
.\.venv\Scripts\python.exe -m repo_agent review --repo . --base HEAD~1 --head HEAD
```

Fix 可以接收独立的 Issue，也可以用 `--review <review.json> --finding R001` 接续评审。每个测试参数填一个 pytest 节点 ID。模型从可见测试和基线失败日志开始定位，任务为修改和验证预留工具轮次。导出的 `patch.diff` 在干净副本中复测。

```powershell
.\.venv\Scripts\python.exe -m repo_agent fix --repo 'D:\Projects\demo' --commit HEAD --issue '恢复旧命令的兼容性' --fail-to-pass 'tests/test_cli.py::test_old_command' --pass-to-pass 'tests/test_cli.py::test_new_command' --image bear-pytest
```

上面的 `bear-pytest` 镜像可以用 `docker build -f repo_agent/Dockerfile.pytest -t bear-pytest repo_agent` 构建。项目有额外依赖时，使用预装这些依赖的本地测试镜像。你也可以对自己信任的项目使用 `--local-tests`，让当前 Python 环境执行 pytest。

### 跑一组可以复核的练习

在 Windows PowerShell 里运行。`demo` 会创建一个练习 Git 仓库，包含旧 `exit` 失效的改动、保留兼容性的对照和一条待修缺陷。

```powershell
uv pip install --python .\.venv\Scripts\python.exe pytest
$cases = .\.venv\Scripts\python.exe -m repo_agent demo
.\.venv\Scripts\python.exe -m repo_agent eval --cases $cases --local-tests
```

结果保存在 `.task_outputs/repo-agent/`。在 `evaluation.json` 查看每题报告和 Precision、Recall、修复通过数。修复评测还会单独添加验收测试，检查旧命令恢复、`/quit` 仍可用。`manifest.json` 和测试补丁副本记录当次使用的 Git 提交和评测输入。评审自动计分按预标注的路径、行号区间和可选关键词一对一匹配，有争议的发现可以对照 `review.json` 复核。

另有一组基于 `more-itertools` 公开缺陷和 PR 的试点评测。Docker 镜像准备好后，使用以下命令拉取案例仓库并运行已固定的提交。

```powershell
git clone --no-checkout https://github.com/more-itertools/more-itertools.git .task_outputs/repo-agent/upstream-more-itertools
.\.venv\Scripts\python.exe -m repo_agent eval --cases repo_agent/benchmarks/more_itertools.json --image bear-pytest
```

### 跑第一批真实仓库对照

`repo_agent/benchmarks/first-formal.json` 固定 Click、humanize 的 Git 提交和公开 Issue 或 PR。四项 Review 中有两个已知回归样本和两个对照样本，分别对照关闭 Skill、基线 Skill 和演化版 Skill。四项 Fix 各跑一次，共 16 次模型任务。验收测试在 Docker 中复测补丁，留出测试只在评分时使用。

```powershell
git clone --no-checkout https://github.com/pallets/click.git .task_outputs/repo-agent/upstream-click
git clone --no-checkout https://github.com/python-humanize/humanize.git .task_outputs/repo-agent/upstream-humanize
.\.venv\Scripts\python.exe -m repo_agent eval --cases repo_agent/benchmarks/first-formal.json --image bear-pytest --validate-only
```

`--validate-only` 无需 API Key。它校验 Review 的差异和标注位置，检查 Fix 的原始提交是否复现故障、参考补丁是否能通过可见和留出测试，结果写入 `validation.json`。正式对照可以使用复测时固定的[演化版清单](repo_agent/benchmarks/evolved-review-skill.md)。该版本来自独立开发样本的反馈。

```powershell
.\.venv\Scripts\python.exe -m repo_agent eval --cases repo_agent/benchmarks/first-formal.json --image bear-pytest --evolved-skill repo_agent/benchmarks/evolved-review-skill.md
```

2026 年 12 月 8 日使用 DeepSeek Flash，在同一组冻结提交与测试上，优化前后各运行 16 次。两项已知回归分别在三组 Review 配置中计分。

| 指标 | 优化前 | 优化后 |
| --- | ---: | ---: |
| 完整 Review 报告 | 10/12 | 12/12 |
| 已标注回归命中 | 2/6 | 6/6 |
| Fix 通过 Docker 留出验收 | 2/4 | 4/4 |

评测中断后，可用已输出的评测目录继续。新结果使用已保存的模型配置、提交、清单和测试。已记录的判分会复用，服务错误和未执行的任务会继续跑。

```powershell
.\.venv\Scripts\python.exe -m repo_agent resume .task_outputs/repo-agent/你的评测目录
```

### 把评审反馈沉淀成规则

`feedback --review <review.json> --note <实际反馈>` 调用 BearCode 的在线 Skill 自进化链路。可以用 `--finding R001` 关联一条发现。模型先提取可复用规则，合并时仅提供新增条目，程序保留原正文并过滤重复规则。候选写入独立草稿目录，包含 `candidate-skill.md`、`skill.diff` 和来源记录。已有明确规则时，可用 `--rule` 直接生成候选。

评测可用 `--evolved-skill <candidate-skill.md>` 加入第三组对照。维护者审核后，可用 `publish --candidate <候选目录> --skill <目标SKILL.md>` 发布。程序会核对原有内容的哈希，下次 Review 就能加载新版本。

## 更多文档

- [从0到1学习了解项目](wiki/从0到1学习了解项目.md)
- [架构设计](wiki/架构设计.md)
- [核心源码阅读指南](wiki/核心源码阅读指南.md)
- [技术亮点](wiki/技术亮点.md)
- [Skills自进化逻辑与实现思路](wiki/Skills自进化逻辑与实现思路.md)
