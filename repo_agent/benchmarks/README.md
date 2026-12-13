# BearCode 仓库评测案例

## 正式 Review 与 Fix

[formal.json](formal.json) 固定 Click、humanize 和 more-itertools 的提交。Review 清单在 `basis` 说明选择理由，在 `reproduction` 保存两版执行的同一段探针及预期输出。预标注记录侧别、可匹配行和关键词。对照案例验证所覆盖接口的预期行为。

| Review 案例 | 已验证的行为 |
| --- | --- |
| `click-stdin-iterator` | 通过 `CliRunner` 迭代标准输入，Head 在结束时将正常终止转换为 `EOFError`。 [Click #2939](https://github.com/pallets/click/issues/2939) |
| `humanize-intword-carry` | 逼近 septillion 的数值在 Head 按低一级单位显示为 `1000.0 sextillion`。 [humanize #346](https://github.com/python-humanize/humanize/pull/346) |
| `extract-monotonic-review` | 新的单调分支吞掉源迭代器抛出的自定义 `ValueError` 子类，报告为索引错误。 [more-itertools #1273](https://github.com/more-itertools/more-itertools/issues/1273) |
| `click-callable-default-regression` | `Option` 对默认值的对齐影响 `CliRunner` 调度，省略参数时执行了本应作为值保留的构造器。 [Click #3121](https://github.com/pallets/click/issues/3121) |
| `click-choice-metavar` | 对照。更改帮助格式后，显式选择项仍能正常解析。 [Click #3578](https://github.com/pallets/click/pull/3578) |
| `humanize-metric-carry` | 对照。参考修复让进位精度符合预期，普通数值输出一致。 [humanize #359](https://github.com/python-humanize/humanize/pull/359) |
| `more-seekable-fix-control` | 对照。零长度缓存的 `peek()` 保留下一项，正常缓存的行为一致。 [more-itertools #1269](https://github.com/more-itertools/more-itertools/pull/1269) |
| `more-value-chain-fix-control` | 对照。修复后透传迭代中的 `TypeError`，普通混合输入的展开结果一致。 [more-itertools #1251](https://github.com/more-itertools/more-itertools/pull/1251) |

Fix 复用原先经过验收的四项任务，补充八项上游修复。可见组结合缺陷复现、稳定的上游 pytest 节点和新增业务例子。隐藏组使用不同测试文件和输入组合。humanize 的源码快照通过测试夹具提供构建生成的版本元数据。

| Fix 案例 | 固定的预期行为 |
| --- | --- |
| `humanize-intcomma` | 大整数分组保留全部数字。 [humanize #392](https://github.com/python-humanize/humanize/pull/392) |
| `humanize-fractional` | 分数舍入到整数后输出整数，保留普通分数和带分数的格式。 [humanize #354](https://github.com/python-humanize/humanize/pull/354) |
| `click-optional-value` | 可选值参数区分省略、无值激活和显式值。 [Click #3084](https://github.com/pallets/click/issues/3084) |
| `click-boolean-default` | 未传布尔标志时保留默认 `True`，显式启用后使用 `False`。 [Click #3111](https://github.com/pallets/click/issues/3111) |
| `click-missing-envvar-hint` | 缺少必填选项时，仅在配置了环境变量的情况下显示变量名。 [Click #2972](https://github.com/pallets/click/pull/2972) |
| `click-callable-flag-value` | `flag_value` 是函数或类时，作为默认值使用时保留对象本身。 [Click #3225](https://github.com/pallets/click/pull/3225) |
| `humanize-intword-rollover` | 大数的尾数舍入进位到下一单位，保留自定义小数精度的行为。 [humanize #346](https://github.com/python-humanize/humanize/pull/346) |
| `humanize-metric-significant-digits` | 尾数进位后保持所需有效数字。 [humanize #359](https://github.com/python-humanize/humanize/pull/359) |
| `more-value-chain-propagates-typeerror` | 区分不可迭代对象及迭代过程中抛出的 `TypeError`。 [more-itertools #1251](https://github.com/more-itertools/more-itertools/pull/1251) |
| `more-seekable-peek-zero-cache` | `maxlen=0` 时读取预览或检查真假值不会消耗下一项。 [more-itertools #1269](https://github.com/more-itertools/more-itertools/pull/1269) |
| `more-one-only-falsey-exception` | 空输入或多元素输入时保留使用方提供的自定义异常对象。 [more-itertools #1279](https://github.com/more-itertools/more-itertools/pull/1279) |
| `more-all-unique-falsey-key` | 使用布尔值为假的可调用 `key`，同时保留不可哈希值处理。 [more-itertools #1311](https://github.com/more-itertools/more-itertools/pull/1311) |

新 Fix 以参考提交的第一父提交为缺陷基线。执行者只获得任务描述、缺陷快照和允许使用的可见测试。冻结补丁、参考版本与隐藏测试由评测宿主单独读取。Docker 校验命令及统计见 [项目评测](../../项目评测.md)。

## Skill 审查评测集

`skill-development.json` 有 3 个标注缺陷和 3 个对照。`skill-validation.json` 有 5 个标注缺陷和 2 个对照。`skill-holdout.json` 有 2 个标注缺陷和 2 个对照。三个集合使用互不重叠的 Git Head，合计 10 个标注缺陷和 7 个对照。

三个清单只包含 Review。开发集供反馈提取，验证集供候选检查，留出集供最终验收。反馈入口对验证集和留出集执行来源隔离。评分和离线复现读取标注字段，模型只收到仓库和审查任务。

## 独立验证用例

| 案例 | 本地复现或对照所观测的行为 | 来源 |
| --- | --- | --- |
| `more-value-chain-typeerror` | 在生成器返回一项后抛出 `TypeError`。引入 `value_chain` 的版本把生成器当成元素返回，修正版本会传递异常。 | [more-itertools #1251](https://github.com/more-itertools/more-itertools/pull/1251) |
| `more-seekable-zero-cache` | 用 `seekable([1, 2], maxlen=0)` 调用 `peek()` 后再 `next()`。缺陷提交得到 `1, 2`，修正后得到 `1, 1`。 | [more-itertools #1269](https://github.com/more-itertools/more-itertools/pull/1269) |
| `more-only-falsey-exception` | 传入布尔值为假的自定义异常作为 `too_long`。初版 `only` 抛出默认的 `ValueError`，修正版本抛出提供的异常。 | [more-itertools #1279](https://github.com/more-itertools/more-itertools/pull/1279) |
| `more-numeric-range-overflow` | 对长度大于 `sys.maxsize` 的 `numeric_range` 做比较或哈希。改动引入内部 `len()` 调用，导致原本可用的比较抛出 `OverflowError`。 | [more-itertools #1345](https://github.com/more-itertools/more-itertools/pull/1345) |
| `more-peekable-forward-slice-overread` | 对记录每次读取的迭代器执行 `peekable(source)[:2]`。基准版本读取两项，变更后读取第三项，切片值仍为前两项。 | [more-itertools 提交](https://github.com/more-itertools/more-itertools/commit/86c2172b2c3c6bfc0463dda18419ce024ba871cf) |
| `click-path-type-control` | 对 `str`、`bytes` 和 `pathlib.Path` 三种 `path_type` 比较类型收窄前后的转换，返回类型保持一致。 | [Click 提交](https://github.com/pallets/click/commit/22177f857a34e3c35ba957553853a37f23feb37e) |
| `humanize-lazy-math-control` | 对 1、1200、1500000 和 −1200 字节比较延迟导入前后的格式化，结果一致。 | [humanize #397](https://github.com/python-humanize/humanize/pull/397) |

旧版 `peekable` 的检查从固定提交提取类定义，使用 Python 标准库执行切片，方便复现依赖 Python 旧版本的行为。humanize 源码快照的检查为构建时生成的版本模块提供测试值。

原 `more-peekable-negative-step` 的多读行为在基准和目标版本上均已存在。修订后的用例使用同一对 Git 提交上可复现的正向切片回归。验证集的 `required_term_groups` 要求每组至少命中一个术语，用于同时核对触发条件和可观察结果。

## 留出用例

| 案例 | 在固定 Git 快照上观察的行为 |
| --- | --- |
| `click-envvar-none-hint` | 没有配置环境变量时，新版错误提示出现 `env var: 'None'`。 |
| `more-concurrent-tee-stub-arity` | 新增 API 默认在运行时返回两个迭代器，同一提交的类型存根声明了单元素元组。 |
| `click-kbd-docs-control` | 文档改用键盘角色前后，正常命令退出码和输出一致。 |
| `humanize-rounding-docs-control` | 文档示例修订前后，1001 秒的格式化结果均为 `17 minutes`。 |

如果本地还没有对应的源码缓存，可从项目根目录获取。已有缓存可直接用于下方的离线校验。

~~~powershell
git clone --no-checkout https://github.com/pallets/click.git .task_outputs/repo-agent/upstream-click
git clone --no-checkout https://github.com/python-humanize/humanize.git .task_outputs/repo-agent/upstream-humanize
git clone --no-checkout https://github.com/more-itertools/more-itertools.git .task_outputs/repo-agent/upstream-more-itertools
.\run.cmd eval --cases repo_agent/benchmarks/skill-development.json --review-image bear-pytest --validate-only
.\run.cmd eval --cases repo_agent/benchmarks/skill-validation.json --review-image bear-pytest --validate-only
.\run.cmd eval --cases repo_agent/benchmarks/skill-holdout.json --review-image bear-pytest --validate-only
~~~

基础校验核对清单、Git 提交和改动行。`--review-image` 在只读快照中执行每题的复现脚本，并精确对照两版输出。对照题可包含符合预期的修复，例如 `all_unique` 开始正确使用为假的可调用对象。模型评测另外记录逐题结果、Precision、Recall 和用量。发布使用冻结的基线、候选和完整案例清单，对照同一模型与预算设置。
