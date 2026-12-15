# BearCode 最新工作区 DeepSeek Flash 实测 · 2026-12-14

当前工作区基于 88909b8，包含未提交优化，运行时 SHA256 为 `eb50bddaa3f45a606552f5781f43015e5509f39f49e1e6f4db1ea16c4b436912`。8 题预检全部通过。沿用 formal.json、冻结 baseline Skill、上游版本和 Docker 镜像，关闭独立 Verifier、技能演化和 Thinking。逐一核对快照的 thinking.type=disabled。只跑 Review。每题 150,000 Token、20 批、40 工具、180 秒，组内上限 850,000 Token、96 请求。评分另限 60,000 Token、20 请求。

[预检](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/validation.json) · [逐题结果](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/evaluation.json) · [Judge 与语义判分](.task_outputs/repo-agent/flash-live-20261214/judge-A/9abd2266c888462f812a732e633c0a28/judge.json) · [判分顺序](.task_outputs/repo-agent/flash-live-20261214/judge-A/9abd2266c888462f812a732e633c0a28/trace.jsonl)

|运行|提交|规则 TP/FP/FN|规则 P/R/F1|正常对照报错题数/已完成|请求|Review Token|各题耗时合计|
|---|---|---|---|---|---|---|---|
|上版 Flash|8/8|1/2/3|33.3%/25%/28.6%|0/4|45|413,714|87.62 秒|
|上版 M4|3/8|0/0/4|未定义/0/0|0/3|34|至少 473,752|1107.94 秒|
|本次 Flash|8/8|1/1/3|50%/25%/33.3%|0/4|50|504,689|147.27 秒|

三批输入哈希和镜像相同，运行时代码不同。M4 仅为历史参考，未验证调整推理档位后的表现。本次规则多报少一条，命中题目变化，未提高召回，Token 增加约 22%。单轮不能证明因果。

## 逐题证据

全部 terminal，无预算中止或最终提交失败。AST 为显式定义调查次数。请求目录中按请求 ID 查看快照。

|案例|规则 TP/FP/FN|请求/批次/工具|AST/探针/工具失败|输入/其中缓存/输出|秒|日志|
|---|---|---|---|---|---|---|
|[click-stdin-iterator](https://github.com/pallets/click/issues/2939)|1/0/0|7/7/10|0/3/1|70485/59264/2830|47.818|[报告与探针](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/f3014d664cd1496b951d6a732774e026/review.json) · [Trace](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/f3014d664cd1496b951d6a732774e026/trace.jsonl) · [请求](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/f3014d664cd1496b951d6a732774e026/snapshots)|
|[humanize-intword-carry](https://github.com/python-humanize/humanize/pull/346)|0/1/1|8/8/11|0/2/4|81851/73344/3063|21.433|[报告与探针](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/6db92e6d469c42b8adecf622daef0d56/review.json) · [Trace](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/6db92e6d469c42b8adecf622daef0d56/trace.jsonl) · [请求](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/6db92e6d469c42b8adecf622daef0d56/snapshots)|
|[click-choice-metavar](https://github.com/pallets/click/pull/3578)|0/0/0|6/6/10|0/2/0|54747/46080/1529|14.379|[报告与探针](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/2f5fbd8b7c004d989cd4c9360b53b76e/review.json) · [Trace](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/2f5fbd8b7c004d989cd4c9360b53b76e/trace.jsonl) · [请求](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/2f5fbd8b7c004d989cd4c9360b53b76e/snapshots)|
|[humanize-metric-carry](https://github.com/python-humanize/humanize/pull/359)|0/0/0|4/4/5|1/2/0|26167/21504/1088|9.459|[报告与探针](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/ddeb568758024a2dbbfb75c2edf890d8/review.json) · [Trace](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/ddeb568758024a2dbbfb75c2edf890d8/trace.jsonl) · [请求](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/ddeb568758024a2dbbfb75c2edf890d8/snapshots)|
|[extract-monotonic-review](https://github.com/more-itertools/more-itertools/issues/1273)|0/0/1|8/8/10|0/2/0|75642/67712/2620|19.576|[报告与探针](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/9e83f77ff1e744a993e9a57bdbbcfacd/review.json) · [Trace](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/9e83f77ff1e744a993e9a57bdbbcfacd/trace.jsonl) · [请求](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/9e83f77ff1e744a993e9a57bdbbcfacd/snapshots)|
|[click-callable-default-regression](https://github.com/pallets/click/issues/3121)|0/0/1|8/8/14|0/0/1|111483/81024/993|8.934|[报告与探针](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/92d00357ab494525adbf3915e345b8a7/review.json) · [Trace](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/92d00357ab494525adbf3915e345b8a7/trace.jsonl) · [请求](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/92d00357ab494525adbf3915e345b8a7/snapshots)|
|[more-seekable-fix-control](https://github.com/more-itertools/more-itertools/pull/1269)|0/0/0|5/5/8|0/1/0|41441/33920/1875|12.141|[报告与探针](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/a7421baf422b4937aacf38db6f5e0831/review.json) · [Trace](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/a7421baf422b4937aacf38db6f5e0831/trace.jsonl) · [请求](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/a7421baf422b4937aacf38db6f5e0831/snapshots)|
|[more-value-chain-fix-control](https://github.com/more-itertools/more-itertools/pull/1251)|0/0/0|4/4/7|0/2/0|27561/22528/1314|13.527|[报告与探针](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/ace8385437dd44a38a8f93b419689aca/review.json) · [Trace](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/ace8385437dd44a38a8f93b419689aca/trace.jsonl) · [请求](.task_outputs/repo-agent/flash-live-20261214/A/50513a2f673549f6ab81cf76f360d204/ace8385437dd44a38a8f93b419689aca/snapshots)|

## 评分分歧与漏报

先由同一型号 Flash 独立盲判两条 Finding，再进行语义匹配。Judge 正确 2/2、覆盖率 100%、未判 0。语义 TP/FP/FN 为 0/2/4，P/R/F1 均为 0，无待复核对。Judge 和审查模型同源，Judge 认可不代表人工确认。

- Click stdin 的 B001 在 Base 超时，B002 只验证 readline，B003 复现 stdout 迭代由 count:0 变为 EOFError。相同包装类、同一变更行，规则命中，语义判为触发对象不同。没有独立完成 stdin 迭代复现。
- Humanize 的 B001 在最大单位附近测试，未覆盖 Gold 指定的进位路径。报告把 99_960 × 10⁹⁶ 除以 10¹⁰⁰ 写成 99960，实际为 9.996，Head 输出 10.0 googol。Judge 引用了真实输出却接受矛盾描述，该判定需复核。B002 在两个版本均因翻译资源加载失败。两次提交错误后成功提交。
- Extract 首次请求已有异常边界。两次探针覆盖索引重复、越界等情况，未构造迭代器自身抛出 ValueError 的输入。
- Click callable 首次请求已经包含赋值和调用位置，最终以文档、测试符合预期结束，未使用行为探针验证回调副作用。四道正常对照都提交空报告。

共 14 次探针、50 个工具批次、75 次调用、6 次工具错误，0 次折叠。跨轮核对未发现上一轮工具结果 ID 缺失。已查两项配置密钥原值未出现在 Review 快照中。下一步建议针对探针输入覆盖和 Judge 数值核验分别做离线验证。

Review 输入 489,377（含缓存 405,376），输出 15,312。评分另有 4 请求，输入 5,301，输出 641。总计 510,631 Token。按 [DeepSeek 公开价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing) 北京时间工作日上午高峰每百万未命中输入 2 元、缓存读取 0.04 元、输出 8 元，合计约 0.32 元。实际费用以账单为准。
