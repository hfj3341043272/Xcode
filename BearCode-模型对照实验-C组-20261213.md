# BearCode 模型能力对照实验 · 第一阶段 C 组

2026-12-13。正式清单 8 题，4 个已知缺陷和 4 个正常对照。只运行 C 组 Review。A、B 待另行启动，未套用旧版本分数。

[C 组完整目录](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077) · [预检与上游复现](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/validation.json) · [逐题规则评分](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/evaluation.json) · [核查数据](.task_outputs/repo-agent/model-comparison-20261213/audit.json)

## 固定条件

提交 `88909b8b4627fca2b7026cd58f56825ae8fd4deb`。启动时只有《项目评测.md》存在本地改动。每道题固定 Git Base、Head，见预检表。baseline Skill 冻结，无演化、无 Fix、关闭独立 Verifier，开启请求快照。使用同一份 Review 提示逻辑，实际工具结果、追加提示取决于调查行为。

清单 SHA256 `79db078dd1c80fcc2eff155babf13e1666e41c4b5f5fd0c1b7af589efbeb3c1f`，Skill SHA256 `ca514586899309c0e03a565e67791e481f8e71ddf6bfcf5890a39482ec8a38ff`。镜像 `sha256:21bd24d32b2f6e26ac2b4c9970f65009f204d523fdbf3e312084c95c52661431`。每个探针 25 秒，单题 150,000 Token、20 工具批次、40 次工具、180 秒，组内 850,000 Token、96 请求。按原 Harness 计量，已发出的响应可能跨过阈值。

| 组 | 模型 / 推理 | 报告完成 | Finding | 规则 P / R / F1 | 语义 P / R / F1 | Judge 精确率 / 覆盖率 |
|---|---|---|---|---|---|---|
| A | DeepSeek Flash 关闭 | 未执行 | — | — | — | — |
| B | DeepSeek Flash 开启 | 未执行 | — | — | — | — |
| C | MiniMax-M4 默认 max | 3/8 | 0 | 未定义 / 0.0% / 0.0% | 未定义 / 0.0% / 0.0% | 未定义 / 未定义 |

规则 TP / FP / FN 为 0 / 0 / 4。对照完成 3/4，已完成对照中有 0 题报告问题。未提交不能视作审查干净。

Anthropic 兼容接口。按[MiniMax 官方文档](https://platform.minimax.cn/docs/api-reference/text-anthropic-api)，M4 强制思考，默认 max。当前适配器未显式传 thinking 或 effort，配置文件的 thinking=false 表示没有主动请求开关。快照中 30/33 次请求记录到 thinking 类型。指定工具请求 9 次，供应商文档仅支持 auto，不能从调用成功推断强制选择生效。A/B 计划的 enabled/disabled 见 [DeepSeek 文档](https://api-docs.deepseek.com/guides/thinking_mode/)，本轮没有验证 B 组。

## 逐题结果

每行案例名链接上游来源。报告含行为探针源代码和 Base/Head 输出，Trace 含工具事件，快照文件名为请求 ID。AST 列依次为定义调查、显式查调用者、返回数据引用数。输入已含缓存。

| 案例 | A / B | C 状态及规则 TP/FP/FN | C 线索 | AST | 请求/批次/工具 | 探针/工具失败 | 输入/缓存/输出 | 秒 | 证据 |
|---|---|---|---|---|---|---|---|---|---|
| [click-stdin-iterator](https://github.com/pallets/click/issues/2939) | 未跑 / 未跑 | failed budget_exceeded 0/0/1 | protocol, exception_boundary | 0/0/0 | 8/8/12 | 2/3 | 125502/93052/11233 | 111.408 | [报告](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/675d9d6b51f64ced8c20e27098ea3903/review.json) · [Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/675d9d6b51f64ced8c20e27098ea3903/trace.jsonl) · [快照](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/675d9d6b51f64ced8c20e27098ea3903/snapshots) |
| [humanize-intword-carry](https://github.com/python-humanize/humanize/pull/346) | 未跑 / 未跑 | failed model_timeout 0/0/1 | 无 | 0/0/0 | 4/3/6 | 0/0 | 27488/19464/11410 | 180.606 | [报告](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/9dd64d9490844ae68cc045936c2c3732/review.json) · [Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/9dd64d9490844ae68cc045936c2c3732/trace.jsonl) · [快照](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/9dd64d9490844ae68cc045936c2c3732/snapshots) |
| [click-choice-metavar](https://github.com/pallets/click/pull/3578) | 未跑 / 未跑 | complete terminal 0/0/0 | 无 | 0/0/0 | 5/5/11 | 0/0 | 61867/39164/10694 | 107.869 | [报告](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/f2319a2d066a45ec9ce5e7688c38f7c7/review.json) · [Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/f2319a2d066a45ec9ce5e7688c38f7c7/trace.jsonl) · [快照](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/f2319a2d066a45ec9ce5e7688c38f7c7/snapshots) |
| [humanize-metric-carry](https://github.com/python-humanize/humanize/pull/359) | 未跑 / 未跑 | failed model_timeout 0/0/0 | 无 | 0/0/0 | 2/1/2 | 0/0 | 4374/2304/12685 | 180.593 | [报告](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/b0ae1a9881264b76bb1e496fd497f5ee/review.json) · [Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/b0ae1a9881264b76bb1e496fd497f5ee/trace.jsonl) · [快照](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/b0ae1a9881264b76bb1e496fd497f5ee/snapshots) |
| [extract-monotonic-review](https://github.com/more-itertools/more-itertools/issues/1273) | 未跑 / 未跑 | failed budget_exceeded 0/0/1 | exception_boundary | 0/0/0 | 2/2/5 | 0/1 | 19957/5472/13285 | 125.435 | [报告](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/2dd36806e3b140c4bad8ed3e2c36132a/review.json) · [Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/2dd36806e3b140c4bad8ed3e2c36132a/trace.jsonl) · [快照](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/2dd36806e3b140c4bad8ed3e2c36132a/snapshots) |
| [click-callable-default-regression](https://github.com/pallets/click/issues/3121) | 未跑 / 未跑 | failed budget_exceeded 0/0/1 | attribute_consumer | 0/0/0 | 6/6/11 | 1/1 | 95459/57216/10311 | 126.269 | [报告](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/ca93f118277748ebb4a10e436746e6bb/review.json) · [Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/ca93f118277748ebb4a10e436746e6bb/trace.jsonl) · [快照](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/ca93f118277748ebb4a10e436746e6bb/snapshots) |
| [more-seekable-fix-control](https://github.com/more-itertools/more-itertools/pull/1269) | 未跑 / 未跑 | complete terminal 0/0/0 | 无 | 0/0/0 | 4/4/7 | 0/0 | 40311/15244/14218 | 140.963 | [报告](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/76338a839384471ab69d393b12ee6ad7/review.json) · [Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/76338a839384471ab69d393b12ee6ad7/trace.jsonl) · [快照](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/76338a839384471ab69d393b12ee6ad7/snapshots) |
| [more-value-chain-fix-control](https://github.com/more-itertools/more-itertools/pull/1251) | 未跑 / 未跑 | complete terminal 0/0/0 | exception_boundary | 0/0/0 | 2/2/3 | 0/0 | 11687/6496/3271 | 134.792 | [报告](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/7f6bc920c9634c7790058a00e384fa9a/review.json) · [Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/7f6bc920c9634c7790058a00e384fa9a/trace.jsonl) · [快照](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/7f6bc920c9634c7790058a00e384fa9a/snapshots) |

## 逐题证据与失败分类

1. **Click 标准输入，报告格式失败。** [请求 85cff0b4](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/675d9d6b51f64ced8c20e27098ea3903/snapshots/85cff0b4db7045d0817aab077b81dd56.json) 收到协议和异常边界。B001 正常迭代由退出码 0 变为 1，B002 文件输入也异常终止。模型在 [请求 7b7bae59](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/675d9d6b51f64ced8c20e27098ea3903/snapshots/7b7bae5936534859a2e26af0ab32b3eb.json)、[请求 44ebe079](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/675d9d6b51f64ced8c20e27098ea3903/snapshots/44ebe07905364a66bce5a3a186921b96.json) 和 [请求 125ae0c5](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/675d9d6b51f64ced8c20e27098ea3903/snapshots/125ae0c55bb44f68b5a8f10e55d165db.json) 都描述了迭代协议被破坏，但行号传字符串 `"119"`，严格整型校验拒绝。候选描述与 Gold 一致，未计命中。[Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/675d9d6b51f64ced8c20e27098ea3903/trace.jsonl)
2. **Humanize 大数进位，超时。** [请求 8eee9033](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/9dd64d9490844ae68cc045936c2c3732/snapshots/8eee90331b414b11a5e13b5d370189f3.json) 含浮点数乘法判断。第三次请求 98.96 秒，输出 11,103 Token。剩余约 76.79 秒时因时间进入收尾，[请求 b7166adb](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/9dd64d9490844ae68cc045936c2c3732/snapshots/b7166adbb6c94970ad59df570b469640.json) 被打断。未运行行为探针，无法验证模型是否识别等价触发条件。预检复现不算模型复现。[Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/9dd64d9490844ae68cc045936c2c3732/trace.jsonl)
3. **Click 可选参数，对照。** 提交了无 Finding 报告，符合本题目标。[Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/f2319a2d066a45ec9ce5e7688c38f7c7/trace.jsonl)
4. **Humanize 有效数字，对照未完成。** 首次响应 110.83 秒，进入收尾，[请求 198e3a0a](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/b0ae1a9881264b76bb1e496fd497f5ee/snapshots/198e3a0a83a44b069599211ab66c928f.json) 被打断。不能算正确通过。[Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/b0ae1a9881264b76bb1e496fd497f5ee/trace.jsonl)
5. **Extract 单调索引，报告格式失败。** [请求 30d9e02d](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/2dd36806e3b140c4bad8ed3e2c36132a/snapshots/30d9e02d1fbc419ba66fb969db2bec1f.json) 收到异常边界。[请求 580a5c76](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/2dd36806e3b140c4bad8ed3e2c36132a/snapshots/580a5c76d0a543a4803093f2984d85d7.json) 给出源迭代器主动抛 ValueError 后被改写为无效索引的例子，未运行探针。行号 `"5263"` 和相关引用均有类型错误。首次响应约 63 秒，余 116.75 秒触发时间预留，只有一轮提交。[Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/2dd36806e3b140c4bad8ed3e2c36132a/trace.jsonl)
6. **Click callable 默认值，探针已复现、判断和提交均有问题。** [请求 80cdce80](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/ca93f118277748ebb4a10e436746e6bb/snapshots/80cdce8061b84743b41c8cf3f9b996cf.json) 已含属性到调用的候选链，随后主动读取了消费方法。[请求 49f4fc0a](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/ca93f118277748ebb4a10e436746e6bb/snapshots/49f4fc0ab0c24bf3b1005e3eb3a4b106.json) 发起 B001。[请求 4a533438](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/ca93f118277748ebb4a10e436746e6bb/snapshots/4a533438950b4fd2b63c6db54c0e1c43.json) 收到 callable_default 从 True 变成 CALLED，raising_default 从 True 变成 RuntimeError。摘要将 callable 差异归为文档预期，另报非 flag 转换错误，引用 core.py:2705 未通过已读检查。余 44,230 Token 和 54.7 秒，上一请求耗时 38.89 秒，根据时间保护跳过纠错。另一候选未提交，不计多报。[Trace](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/ca93f118277748ebb4a10e436746e6bb/trace.jsonl)
7. **Seekable 对照。** 第三次响应 122.17 秒，收尾提交无 Finding，符合目标。[请求 064f0852](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/76338a839384471ab69d393b12ee6ad7/snapshots/064f08527d944a89b45c60bd9a941b5e.json)
8. **Value chain 对照。** 首次响应 123.71 秒，随后仍在时限内提交无 Finding，符合目标。[请求 cfaa0907](.task_outputs/repo-agent/model-comparison-20261213/C/47e69479e9c747fcb2aff6f6c9225077/7f6bc920c9634c7790058a00e384fa9a/snapshots/cfaa0907348040508578be67119a0f23.json)

## 成本和评分边界

预检 8/8。C 组最终 partial。8 题耗时合计 1107.935 秒，34 次请求，31 个实际批次，57 次工具调用。输入 386,645（含缓存 238,412），输出 87,107，共 473,752 Token。两次 model_timeout 没有最终用量，已从 Trace 补计这两题此前返回的请求。按 [MiniMax 国内公开单价](https://platform.minimax.cn/docs/guides/pricing-paygo) 每百万普通输入 5 元、缓存读取 0.30 元、输出 20 元估算约 2.55 元。实际费用无账单，未计中断请求可能发生的收费。A、B 无可比较费用。

共 3 次 compare_behavior，均在 Click 两题并观察到差异。探针程序本身完成，stdin 异常退出指被测 CLI。3 题收到自动线索，未见显式 AST 定义或调用者查询。逐次核对下一请求的工具结果 ID，未发现缺失。未在请求消息中匹配到完整标准脚本，快照未检出两份配置密钥的原值。这些检查无法证明每个片段都得到有效理解。

[评分准备结果](.task_outputs/repo-agent/model-comparison-20261213/judge-C/d08697418f2140aa9104644de419c687/judge.json) 仅执行 prepare-only。8 题均无有效 Finding，未判 0，无候选可独立判断或语义配对，两项模型调用均为 0。语义召回和 F1 是空集计分，不能推断语义判分能力。后续组固定 DeepSeek Flash、Anthropic、关闭 Thinking，独立 Judge 先于语义匹配，评分另限 20 请求、60,000 Token、60 秒。未对草稿补判。

## 工程判断与下一步

已验证 5 次工具失败都在 submit_review，涉及 3 题。另 2 题超时。3 次 budget_exceeded 均发生在提交受阻后，未耗尽组限或 20 个工具批次。[时间预留与重试](repo_agent/runtime.py) 第 245、337–354 行以最近响应耗时及预算决定收尾和纠错。长响应会压缩纠错机会，但不足以证明放宽时限就能提高得分。

优先核对 [提交结构与引用校验](repo_agent/review.py) 第 128、665 行和 [模型适配](agents/model_adapter.py) 第 252–281 行。单独复查数字字符串出现在哪个边界、强制工具选项是否被供应商执行，并用离线回放验证纠错。保持验收标准。Click 默认值还需要区分文档意图与兼容性影响。

单次观察表明 M4 能沿部分线索复现行为，也可能误判影响。当前可确认的直接损失集中在交付和超时。没有证据证明 AST 无效、Judge 错判或 M4 优于 Flash。后续分阶段运行 A、B，固定 runtime SHA256 `e37770d73efdc1d364b8b10a17f9be364a6b6086186f4ab28e871e9c059667f9` 和以上条件，观察同题调查与验收轨迹，本次不改实现。
