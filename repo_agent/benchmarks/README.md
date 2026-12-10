# Skill 审查评测集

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
